use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use corpus_index::{
    aux_path, configured_threads, index_path, pack_aux_with_window_and_workers,
    pack_with_window_and_workers, Filter, KernelMeta, PackedAux, PackedIndex, PageQuery,
    DEFAULT_WINDOW_LOG,
};
use serde::Deserialize;
use serde_json::json;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[derive(Parser)]
#[command(about = "Pack, verify, and search a lossless SASS corpus index")]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Pack an existing v1 index and publish search.v3 atomically.
    Pack(IndexPackOptions),
    /// Pack legacy PTX/source/map shards into aux.v1 without changing them.
    PackAux(AuxPackOptions),
    /// Fully validate structure, ranges, hashes, and reconstruction.
    Verify {
        index: PathBuf,
        #[arg(long, default_value_t = 1,
              value_parser = clap::value_parser!(u32).range(1..=256))]
        workers: u32,
    },
    /// Fully validate every auxiliary frame and logical file hash.
    VerifyAux {
        aux: PathBuf,
        #[arg(long, default_value_t = 1,
              value_parser = clap::value_parser!(u32).range(1..=256))]
        workers: u32,
    },
    /// Regex-search every instruction without a match-count cap.
    Search {
        index: PathBuf,
        #[arg(short, long)]
        query: String,
        #[arg(long)]
        query_b: Option<String>,
        #[arg(short = 'i', long)]
        ignore_case: bool,
        #[arg(long, default_value_t = 3)]
        examples: usize,
    },
    /// Print one reconstructed kernel as JSON [[address,text], ...].
    Kernel { index: PathBuf, id: u32 },
    /// Keep one verified index resident and answer newline-delimited JSON requests.
    Serve {
        index: PathBuf,
        /// Also answer on this unix socket, one thread per connection, over
        /// the SAME resident index. Each connection is an independent
        /// request/response channel with its own handshake.
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Time each search phase for one query (development benchmark).
    Bench {
        index: PathBuf,
        #[arg(short, long)]
        query: String,
        #[arg(short = 'i', long)]
        ignore_case: bool,
        #[arg(long, default_value_t = 3)]
        examples: usize,
        #[arg(long, default_value_t = 100)]
        limit: usize,
        /// Also time the old one-entry-at-a-time dictionary pass.
        #[arg(long)]
        reference: bool,
        #[arg(long, default_value_t = 1)]
        repeat: usize,
    },
}

#[derive(clap::Args)]
struct PackOptions {
    root: PathBuf,
    #[arg(short, long)]
    output: Option<PathBuf>,
    #[arg(long, default_value_t = 19,
          value_parser = clap::value_parser!(i32).range(1..=22))]
    level: i32,
    /// Zstd long-distance window log (27 = 128 MiB maximum).
    #[arg(long = "window-log", visible_alias = "long", default_value_t = DEFAULT_WINDOW_LOG,
          value_parser = clap::value_parser!(u32).range(10..=27))]
    window_log: u32,
}

#[derive(clap::Args)]
struct IndexPackOptions {
    #[command(flatten)]
    pack: PackOptions,
    /// Worker budget for scanning, dictionary construction, remapping, and verification.
    #[arg(long, default_value_t = 1,
          value_parser = clap::value_parser!(u32).range(1..=256))]
    workers: u32,
    /// Zstd threads for the three canonical frames. Changes physical bytes.
    #[arg(long, default_value_t = 1,
          value_parser = clap::value_parser!(u32).range(1..=256))]
    zstd_workers: u32,
}

#[derive(clap::Args)]
struct AuxPackOptions {
    #[command(flatten)]
    pack: PackOptions,
    /// Concurrent frame-compression workers (output remains deterministic).
    #[arg(long, default_value_t = 1,
          value_parser = clap::value_parser!(u32).range(1..=256))]
    workers: u32,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Request {
    Search {
        query: String,
        #[serde(default)]
        query_b: Option<String>,
        #[serde(default)]
        ignore_case: bool,
        #[serde(default = "default_examples")]
        examples: usize,
    },
    /// Rank, filter, and paginate inside the helper: the viewer's search page.
    SearchPage {
        query: String,
        #[serde(default)]
        query_b: Option<String>,
        #[serde(default)]
        ignore_case: bool,
        #[serde(default = "default_examples")]
        examples: usize,
        /// Neighbour rows around each single-search example (0 = none).
        #[serde(default)]
        context: usize,
        #[serde(default = "default_limit")]
        limit: usize,
        #[serde(default)]
        offset: usize,
        /// Empty (or absent) means every architecture.
        #[serde(default)]
        arch: String,
        #[serde(default)]
        ptx: Filter,
        #[serde(default)]
        src: Filter,
        /// Kernels the viewer's source-twin join marks as carrying PTX and source; read
        /// only when `ptx`/`src` filter.
        #[serde(default)]
        joined: Vec<u32>,
        /// Allowed kernels (cubin-name filter); empty = no filter.
        #[serde(default)]
        keep: Vec<u32>,
    },
    Kernel {
        id: u32,
    },
    AuxSlice {
        kind: String,
        shard: u32,
        offset: u64,
        len: u64,
    },
    AuxMap {
        kind: String,
        shard: u32,
        id: u32,
    },
}

fn default_examples() -> usize {
    3
}

fn default_limit() -> usize {
    100
}

/// Ops this build answers, so the viewer can pick the page path and still work
/// with an older helper.
const OPS: [&str; 5] = ["search", "search_page", "kernel", "aux_slice", "aux_map"];

/// One resident index, shared by the stdin channel and every socket channel.
struct Resident {
    index: PackedIndex,
    meta: Option<KernelMeta>,
    /// Auxiliary reads mutate a decompression cache, so they lock (ms reads;
    /// searches never lock).
    aux: Mutex<Option<PackedAux>>,
}

impl Resident {
    fn hello(&self) -> serde_json::Value {
        json!({
            "ok": true,
            "manifest": self.index.manifest,
            "aux_manifest": self.aux.lock().ok()
                .and_then(|aux| aux.as_ref().map(|packed| json!(packed.manifest))),
            "ops": OPS,
            "kernel_meta": self.meta.is_some(),
            "threads": configured_threads(),
        })
    }
}

/// Bind one private unix socket, replacing a stale file at the same path.
fn bind_socket(path: &Path) -> Result<UnixListener> {
    if path.exists() {
        std::fs::remove_file(path)
            .with_context(|| format!("remove stale socket {}", path.display()))?;
    }
    let listener = UnixListener::bind(path)
        .with_context(|| format!("bind socket {}", path.display()))?;
    // Owner-only: this box is public and any local process could drive the helper.
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
        .with_context(|| format!("restrict socket {}", path.display()))?;
    Ok(listener)
}

/// Answer newline-delimited JSON requests on one channel until it closes.
fn serve_channel(state: &Resident, input: impl BufRead, mut out: impl Write) -> Result<()> {
    writeln!(out, "{}", state.hello())?;
    out.flush()?;
    for line in input.lines() {
        let response = (|| -> Result<serde_json::Value> {
            Ok(match serde_json::from_str::<Request>(&line?)? {
                Request::Search {
                    query,
                    query_b,
                    ignore_case,
                    examples,
                } => json!({
                    "ok": true,
                    "result": state.index.search(
                        &query, query_b.as_deref(), ignore_case, examples)?,
                }),
                Request::SearchPage {
                    query,
                    query_b,
                    ignore_case,
                    examples,
                    context,
                    limit,
                    offset,
                    arch,
                    ptx,
                    src,
                    joined,
                    keep,
                } => json!({
                    "ok": true,
                    "result": state.index.search_page(
                        state.meta.as_ref().context("kernel metadata is unavailable")?,
                        &PageQuery {
                            query: &query,
                            query_b: query_b.as_deref(),
                            ignore_case,
                            examples,
                            context,
                            limit,
                            offset,
                            arch: &arch,
                            ptx,
                            src,
                            joined: &joined,
                            keep: &keep,
                        },
                    )?,
                }),
                Request::Kernel { id } => json!({"ok": true, "rows": state.index.kernel(id)?}),
                Request::AuxSlice {
                    kind,
                    shard,
                    offset,
                    len,
                } => {
                    let mut aux = state.aux.lock().map_err(|_| {
                        anyhow::anyhow!("corpus auxiliary lock poisoned")
                    })?;
                    let aux = aux
                        .as_mut()
                        .context("packed corpus auxiliary data is unavailable")?;
                    json!({"ok": true, "text": aux.text(&kind, shard, offset, len)?})
                }
                Request::AuxMap { kind, shard, id } => {
                    let mut aux = state.aux.lock().map_err(|_| {
                        anyhow::anyhow!("corpus auxiliary lock poisoned")
                    })?;
                    let aux = aux
                        .as_mut()
                        .context("packed corpus auxiliary data is unavailable")?;
                    json!({"ok": true, "value": aux.map(&kind, shard, id)?})
                }
            })
        })()
        .unwrap_or_else(|error| json!({"ok": false, "error": format!("{error:#}")}));
        writeln!(out, "{response}")?;
        out.flush()?;
    }
    Ok(())
}

fn serve(
    index: PackedIndex,
    aux: Option<PackedAux>,
    meta: Option<KernelMeta>,
    socket: Option<PathBuf>,
) -> Result<()> {
    let state = Arc::new(Resident {
        index,
        meta,
        aux: Mutex::new(aux),
    });
    if let Some(path) = socket {
        let listener = bind_socket(&path)?;
        let shared = Arc::clone(&state);
        // One thread per connection over one resident index.
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else { break };
                let state = Arc::clone(&shared);
                std::thread::spawn(move || {
                    let reader = match stream.try_clone() {
                        Ok(reader) => BufReader::new(reader),
                        Err(_) => return,
                    };
                    let _ = serve_channel(&state, reader, BufWriter::new(stream));
                });
            }
        });
    }
    // The stdin channel owns the lifetime: when it closes, everything exits.
    serve_channel(&state, io::stdin().lock(), io::stdout().lock())
}

fn attached_aux(index_path: &std::path::Path, index: &PackedIndex) -> Option<PackedAux> {
    let path = index_path.parent()?.join("aux.v1");
    if !path.exists() {
        return None;
    }
    match PackedAux::open(&path) {
        Ok(aux) if aux.manifest.kernels_sha256 == index.manifest.kernels_sha256 => Some(aux),
        Ok(_) => {
            eprintln!("ignoring corpus auxiliary data for different kernel metadata");
            None
        }
        Err(error) => {
            eprintln!("ignoring invalid corpus auxiliary data: {error:#}");
            None
        }
    }
}

/// Kernel filter metadata when `kernels.jsonl` sits beside the index and matches
/// its manifest; without it only `search_page` is off.
fn attached_meta(index_path: &std::path::Path, index: &PackedIndex) -> Option<KernelMeta> {
    match KernelMeta::open(index_path, &index.manifest) {
        Ok(meta) => Some(meta),
        Err(error) => {
            eprintln!("ignoring corpus kernel metadata: {error:#}");
            None
        }
    }
}

fn main() -> Result<()> {
    match Args::parse().command {
        Command::Pack(options) => println!(
            "{}",
            pack_with_window_and_workers(
                &options.pack.root,
                options.pack.output.as_deref(),
                options.pack.level,
                options.pack.window_log,
                options.workers as usize,
                options.zstd_workers as usize,
            )?
            .display()
        ),
        Command::PackAux(options) => println!(
            "{}",
            pack_aux_with_window_and_workers(
                &options.pack.root,
                options.pack.output.as_deref(),
                options.pack.level,
                options.pack.window_log,
                options.workers as usize,
            )?
            .display()
        ),
        Command::Verify { index, workers } => {
            let manifest = PackedIndex::verify_with_workers(&index_path(&index), workers as usize)?;
            println!("{}", serde_json::to_string(&manifest)?);
        }
        Command::VerifyAux { aux, workers } => {
            let aux = PackedAux::open_with_workers(&aux_path(&aux), workers as usize)?;
            println!("{}", serde_json::to_string(&aux.manifest)?);
        }
        Command::Search {
            index,
            query,
            query_b,
            ignore_case,
            examples,
        } => {
            let index = PackedIndex::open(&index_path(&index))?;
            let result = index.search(&query, query_b.as_deref(), ignore_case, examples)?;
            println!("{}", serde_json::to_string(&result)?);
        }
        Command::Kernel { index, id } => {
            let index = PackedIndex::open(&index_path(&index))?;
            println!("{}", serde_json::to_string(&index.kernel(id)?)?);
        }
        Command::Bench {
            index,
            query,
            ignore_case,
            examples,
            limit,
            reference,
            repeat,
        } => {
            rayon::ThreadPoolBuilder::new()
                .num_threads(configured_threads())
                .build_global()
                .context("build corpus-index search pool")?;
            let path = index_path(&index);
            let index = PackedIndex::open(&path)?;
            for _ in 0..repeat.max(1) {
                let phases = corpus_index::search::phase_timings(
                    &index,
                    &query,
                    ignore_case,
                    examples,
                    limit,
                    reference,
                )?;
                let report: serde_json::Map<String, serde_json::Value> = phases
                    .into_iter()
                    .map(|(phase, ms, count)| {
                        (phase.to_owned(), json!({"ms": ms, "n": count}))
                    })
                    .collect();
                println!(
                    "{}",
                    serde_json::to_string(&json!({
                        "query": query,
                        "threads": configured_threads(),
                        "phases": report,
                    }))?
                );
            }
        }
        Command::Serve { index, socket } => {
            let path = index_path(&index);
            // One bounded pool: the viewer starts a helper per member on a shared box.
            rayon::ThreadPoolBuilder::new()
                .num_threads(configured_threads())
                .build_global()
                .context("build corpus-index search pool")?;
            let index = PackedIndex::open(&path)?;
            let aux = attached_aux(&path, &index);
            let meta = attached_meta(&path, &index);
            serve(index, aux, meta, socket)?;
        }
    }
    Ok(())
}
