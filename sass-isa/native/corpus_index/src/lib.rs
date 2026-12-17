use ahash::{AHashMap, RandomState as AHashRandomState};
use anyhow::{bail, Context, Result};
use hashbrown::hash_map::RawEntryMut;
use memchr::memchr_iter;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

pub mod search;
pub use search::{BitSet, Filter, KernelMeta, PageQuery, SearchPage};

mod packer;
pub use packer::*;
mod scan;
use scan::*;
mod auxpack;
pub use auxpack::*;
mod reader;
use reader::*;
#[cfg(test)]
mod tests;

const MAGIC_V2: &[u8; 8] = b"SASSIDX2";
const MAGIC: &[u8; 8] = b"SASSIDX3";
const FORMAT: &str = "sass-corpus-search";
const VERSION_V2: u32 = 2;
const VERSION: u32 = 3;
const DEFAULT_NAME: &str = "search.v3";
const LEGACY_NAME: &str = "search.v2";
const AUX_MAGIC: &[u8; 8] = b"SASSAUX1";
const AUX_FORMAT: &str = "sass-corpus-aux";
const AUX_VERSION: u32 = 1;
const AUX_DEFAULT_NAME: &str = "aux.v1";
/// Recommended and maximum supported zstd window (2^27 = 128 MiB).
pub const DEFAULT_WINDOW_LOG: u32 = 27;
const MIN_WINDOW_LOG: u32 = 10;

// Bound allocations before any attacker-controlled compressed payload is
// decoded. Dictionary and ID streams use the same 2 GiB decoded-size ceiling.
const MAX_FILE_BYTES: u64 = 512 << 20;
const MAX_MANIFEST_BYTES: u64 = 64 << 10;
const MAX_DICTIONARY_RAW_BYTES: u64 = 2 << 30;
const MAX_IDS_RAW_BYTES: u64 = 2 << 30;
const MAX_BOUNDARIES_RAW_BYTES: u64 = 64 << 20;
const MAX_DICTIONARY_ENTRIES: u32 = 64_000_000;
const MAX_KERNELS: u32 = 8_000_000;
const MAX_INSTRUCTIONS: u64 = 500_000_000;
pub const MAX_EXAMPLES: usize = 20;
/// Most neighbour rows a single-search example window may ask for per side.
pub const MAX_EXAMPLE_CONTEXT: usize = 4;

// Auxiliary blobs are independently framed per existing shard.  This keeps a
// kernel read bounded to one shard while leaving ample headroom over today's
// largest (34 MiB raw) source-map shard.
const MAX_AUX_FILE_BYTES: u64 = 2 << 30;
const MAX_AUX_MANIFEST_BYTES: u64 = 1 << 20;
const MAX_AUX_ENTRIES: usize = 4096;
const MAX_AUX_ENTRY_RAW_BYTES: u64 = 512 << 20;
const MAX_AUX_ENTRY_COMPRESSED_BYTES: u64 = 512 << 20;
const MAX_AUX_TOTAL_RAW_BYTES: u64 = 16 << 30;
const MAX_PACK_WORKERS: usize = 256;
const MAX_AUX_WORKERS: usize = MAX_PACK_WORKERS;
const MAX_SASS_SHARD_HANDLES: usize = 256;
// Charge cached maps by their full verified raw JSON size, not compressed size.
// A larger valid frame remains usable, but only as the cache's sole entry.
const AUX_CACHE_BUDGET_BYTES: u64 = 256 << 20;
// Parallel staged verification retains compressed + decoded bytes and zstd's
// window per lane.  Bound the lane count by a conservative aggregate charge;
// callers can request fewer workers, but never multiply valid hostile frames
// into an unbounded allocation.
const AUX_VERIFY_BUDGET_BYTES: u64 = 8 << 30;
const AUX_KINDS: [(&str, &str); 4] = [
    ("ptx", "txt"),
    ("linemap", "json"),
    ("src", "txt"),
    ("srcmap", "json"),
];

#[derive(Debug, Deserialize)]
struct KernelRecord {
    id: u32,
    n_sass: u64,
    shard: u32,
    s_off: u64,
    s_len: u64,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    format: String,
    version: u32,
    id_width: u8,
    dictionary_entries: u32,
    kernels: u32,
    instructions: u64,
    dictionary_raw_bytes: u64,
    ids_raw_bytes: u64,
    boundaries_raw_bytes: u64,
    dictionary_compressed_bytes: u64,
    ids_compressed_bytes: u64,
    boundaries_compressed_bytes: u64,
    dictionary_sha256: String,
    ids_sha256: String,
    boundaries_sha256: String,
    index_sha256: String,
    logical_sass_sha256: String,
    pub kernels_sha256: String,
}

#[derive(Debug)]
pub struct PackedIndex {
    pub manifest: Manifest,
    dictionary: Dictionary,
    ids: Vec<u32>,
    boundaries: Vec<u64>,
}

/// Unique instruction texts as ONE newline-joined blob plus start offsets.
///
/// A `Vec<String>` costs an allocation and ~50 bytes of overhead per entry;
/// the largest member has 36M entries, so this saves gigabytes of resident
/// memory per helper process. The blob also doubles as the haystack for the
/// search prefilter (see `search::prefilter_pattern`).
#[derive(Debug, Default)]
pub struct Dictionary {
    blob: Vec<u8>,
    /// `entries + 1` offsets: entry `i` is `blob[starts[i]..starts[i+1] - 1]`
    /// (the byte before `starts[i+1]` is always the `\n` joiner).
    starts: Vec<u32>,
}

impl Dictionary {
    fn with_capacity(entries: usize, bytes: usize) -> Self {
        let mut starts = Vec::with_capacity(entries + 1);
        starts.push(0);
        Self {
            blob: Vec::with_capacity(bytes),
            starts,
        }
    }

    /// Append one entry. The bytes must already be valid UTF-8.
    fn push(&mut self, text: &[u8]) {
        self.blob.extend_from_slice(text);
        self.blob.push(b'\n');
        self.starts.push(self.blob.len() as u32);
    }

    /// Build a dictionary from plain strings (tests and callers without a file).
    pub fn from_texts(texts: &[&str]) -> Self {
        let bytes = texts.iter().map(|text| text.len() + 1).sum();
        let mut dictionary = Self::with_capacity(texts.len(), bytes);
        for text in texts {
            dictionary.push(text.as_bytes());
        }
        dictionary
    }

    pub fn len(&self) -> usize {
        self.starts.len() - 1
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Text of one entry. Every entry was UTF-8 validated when it was read.
    #[inline]
    pub fn text(&self, id: u32) -> &str {
        let start = self.starts[id as usize] as usize;
        let end = self.starts[id as usize + 1] as usize - 1;
        unsafe { std::str::from_utf8_unchecked(&self.blob[start..end]) }
    }

    /// Byte offset of one entry in the blob (`len()` is a valid argument).
    #[inline]
    pub(crate) fn start(&self, entry: usize) -> usize {
        self.starts[entry] as usize
    }

    /// Entries `first..last` as one `\n`-joined, `\n`-terminated slice.
    pub(crate) fn slice(&self, first: usize, last: usize) -> &str {
        let bytes = &self.blob[self.start(first)..self.start(last)];
        unsafe { std::str::from_utf8_unchecked(bytes) }
    }
}

#[derive(Debug, Serialize)]
pub struct Match {
    pub id: u32,
    pub count: u64,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub examples: Vec<String>,
    /// Kernel-relative byte address of each `examples` line (row * 16), so
    /// the viewer can jump to the instruction and recover its control word.
    /// Parallel to `examples`; empty in pair (proximity) mode.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub example_addrs: Vec<u64>,
    /// With `context > 0`: the example lines PLUS their neighbours, as
    /// merged ±context windows over the match anchors — (addr, text,
    /// is_match) rows in program order, no row emitted twice even when
    /// windows touch or overlap. Empty when no context was asked for.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub example_ctx: Vec<(u64, String, bool)>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub pairs: Vec<(u64, String, u64, String)>,
}

#[derive(Debug, Serialize)]
pub struct SearchResult {
    pub instructions: u64,
    pub matches: Vec<Match>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AuxEntry {
    pub kind: String,
    pub shard: u32,
    pub raw_bytes: u64,
    pub compressed_bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AuxManifest {
    format: String,
    version: u32,
    pub kernels_sha256: String,
    pub entries: Vec<AuxEntry>,
    pub logical_bytes: u64,
    pub logical_sha256: String,
}

/// A fully verified auxiliary container. Frames are decoded lazily into one
/// shared raw-byte-budgeted LRU instead of retaining the full corpus.
#[derive(Debug)]
pub struct PackedAux {
    pub manifest: AuxManifest,
    file: File,
    entries: HashMap<(String, u32), (u64, AuxEntry)>,
    cache: AuxCache,
}

type AuxKey = (String, u32);

#[derive(Debug)]
enum AuxCacheValue {
    Bytes(Vec<u8>),
    Map(serde_json::Map<String, serde_json::Value>),
}

#[derive(Debug)]
struct AuxCacheEntry {
    key: AuxKey,
    value: AuxCacheValue,
    weight: u64,
}

#[derive(Debug)]
struct AuxCache {
    entries: VecDeque<AuxCacheEntry>,
    weight: u64,
    budget: u64,
}

impl AuxCache {
    fn new(budget: u64) -> Self {
        Self {
            entries: VecDeque::new(),
            weight: 0,
            budget,
        }
    }

    fn touch(&mut self, key: &AuxKey) -> bool {
        let Some(index) = self.entries.iter().position(|entry| &entry.key == key) else {
            return false;
        };
        let entry = self.entries.remove(index).expect("cache entry exists");
        self.entries.push_back(entry);
        true
    }

    fn reserve(&mut self, incoming: u64) {
        while self.weight.saturating_add(incoming) > self.budget {
            let Some(entry) = self.entries.pop_front() else {
                break;
            };
            self.weight -= entry.weight;
        }
    }

    fn insert(&mut self, key: AuxKey, value: AuxCacheValue, weight: u64) {
        self.reserve(weight);
        self.weight += weight;
        self.entries.push_back(AuxCacheEntry { key, value, weight });
    }

    fn get(&self, key: &AuxKey) -> Option<&AuxCacheValue> {
        self.entries
            .iter()
            .find(|entry| &entry.key == key)
            .map(|entry| &entry.value)
    }
}

struct Scratch(Vec<PathBuf>);

impl Scratch {
    fn add(&mut self, path: PathBuf) -> PathBuf {
        self.0.push(path.clone());
        path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        for path in &self.0 {
            let _ = fs::remove_file(path);
        }
    }
}

/// Worker threads for one resident helper process.
///
/// The viewer federation runs one helper PER member, so a machine-wide default
/// would multiply into ten full-width pools on a shared box. `CORPUS_INDEX_THREADS`
/// overrides the small default.
pub fn configured_threads() -> usize {
    let available = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1);
    match std::env::var("CORPUS_INDEX_THREADS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
    {
        Some(threads) if threads >= 1 => threads.min(MAX_PACK_WORKERS),
        _ => available.clamp(1, 8),
    }
}

pub fn index_path(path: &Path) -> PathBuf {
    if path.is_dir() {
        let current = path.join(DEFAULT_NAME);
        let legacy = path.join(LEGACY_NAME);
        if current.exists() || !legacy.exists() {
            current
        } else {
            legacy
        }
    } else {
        path.to_owned()
    }
}

pub fn aux_path(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.join(AUX_DEFAULT_NAME)
    } else {
        path.to_owned()
    }
}

