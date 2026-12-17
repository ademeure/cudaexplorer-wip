//! The per-shard auxiliary blob (`aux.v1`): packing, validation and reads.

use super::*;

pub(super) fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

pub(super) fn aux_kind_rank(kind: &str) -> Option<usize> {
    AUX_KINDS.iter().position(|(name, _)| *name == kind)
}

pub(super) fn aux_logical_sha(entries: &[AuxEntry]) -> String {
    let mut hash = Sha256::new();
    hash.update(b"sass-corpus-aux-logical-v1\0");
    for entry in entries {
        hash.update(entry.kind.as_bytes());
        hash.update([0]);
        hash.update(entry.shard.to_le_bytes());
        hash.update(entry.raw_bytes.to_le_bytes());
        hash.update(entry.sha256.as_bytes());
    }
    finish_hash(hash)
}

pub(super) fn validate_aux_manifest(
    manifest: &AuxManifest,
    manifest_len: u64,
    physical_len: u64,
) -> Result<()> {
    if manifest.format != AUX_FORMAT || manifest.version != AUX_VERSION {
        bail!("unsupported corpus-aux format/version");
    }
    if manifest.entries.is_empty() || manifest.entries.len() > MAX_AUX_ENTRIES {
        bail!("invalid corpus-aux entry count");
    }
    if !valid_sha256(&manifest.kernels_sha256) || !valid_sha256(&manifest.logical_sha256) {
        bail!("invalid corpus-aux SHA-256");
    }
    let mut previous = None;
    let mut logical_bytes = 0_u64;
    let mut physical_bytes = 12_u64
        .checked_add(manifest_len)
        .context("corpus-aux size overflow")?;
    for entry in &manifest.entries {
        let rank = aux_kind_rank(&entry.kind).context("unknown corpus-aux kind")?;
        let key = (rank, entry.shard);
        if previous.is_some_and(|old| old >= key) {
            bail!("corpus-aux entries are duplicated or out of order");
        }
        previous = Some(key);
        if entry.raw_bytes > MAX_AUX_ENTRY_RAW_BYTES
            || entry.compressed_bytes == 0
            || entry.compressed_bytes > MAX_AUX_ENTRY_COMPRESSED_BYTES
            || !valid_sha256(&entry.sha256)
        {
            bail!("corpus-aux entry exceeds format limits");
        }
        logical_bytes = logical_bytes
            .checked_add(entry.raw_bytes)
            .context("corpus-aux logical size overflow")?;
        physical_bytes = physical_bytes
            .checked_add(entry.compressed_bytes)
            .context("corpus-aux physical size overflow")?;
    }
    if logical_bytes != manifest.logical_bytes
        || logical_bytes > MAX_AUX_TOTAL_RAW_BYTES
        || aux_logical_sha(&manifest.entries) != manifest.logical_sha256
    {
        bail!("corpus-aux logical identity mismatch");
    }
    if physical_bytes != physical_len {
        bail!("corpus-aux physical length mismatch");
    }
    Ok(())
}

pub(super) fn decode_aux_section(compressed: &[u8], raw_len: u64, hash: &str) -> Result<Vec<u8>> {
    // Standard zstd magic plus the frame-header checksum flag.  The generic
    // decoder below additionally rejects concatenated/trailing frames.
    if compressed.get(..4) != Some(&[0x28, 0xb5, 0x2f, 0xfd])
        || compressed.get(4).is_none_or(|byte| byte & 0x04 == 0)
    {
        bail!("corpus-aux entry is not one checksummed zstd frame");
    }
    decode_section(compressed, raw_len, hash)
}

pub(super) fn validate_aux_raw(entry: &AuxEntry, raw: &[u8]) -> Result<()> {
    let kind = entry.kind.as_str();
    let shard = entry.shard;
    if matches!(kind, "linemap" | "srcmap") {
        let map = serde_json::from_slice::<serde_json::Value>(raw)
            .with_context(|| format!("invalid {kind} shard {shard} JSON"))?;
        let object = map.as_object().context("corpus-aux map is not an object")?;
        if object.keys().any(|key| key.parse::<u32>().is_err()) {
            bail!("corpus-aux map contains a non-kernel key");
        }
    } else {
        std::str::from_utf8(raw).with_context(|| format!("invalid {kind} shard {shard} UTF-8"))?;
    }
    Ok(())
}

pub(super) fn verify_aux_entries(
    file: &Mutex<File>,
    indexed: &[(u64, AuxEntry)],
    requested_workers: usize,
) -> Result<()> {
    let max_charge = indexed
        .iter()
        .map(|(_offset, entry)| {
            let decoded = entry.raw_bytes.saturating_mul(2);
            decoded
                .saturating_add(entry.compressed_bytes)
                .saturating_add(1_u64 << DEFAULT_WINDOW_LOG)
        })
        .max()
        .unwrap_or(1);
    let memory_workers =
        usize::try_from((AUX_VERIFY_BUDGET_BYTES / max_charge).max(1)).unwrap_or(usize::MAX);
    let workers = requested_workers
        .min(memory_workers)
        .min(indexed.len())
        .max(1);
    let next = AtomicUsize::new(0);
    let mut completed = std::thread::scope(|scope| -> Result<Vec<(usize, Result<()>)>> {
        let handles = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut completed = Vec::new();
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        if index >= indexed.len() {
                            break;
                        }
                        let (offset, entry) = &indexed[index];
                        let result = (|| -> Result<()> {
                            let compressed_len = usize::try_from(entry.compressed_bytes)?;
                            let mut compressed =
                                allocate(compressed_len, "corpus-aux compressed entry")?;
                            {
                                let mut file = file.lock().map_err(|_| {
                                    anyhow::anyhow!("corpus-aux file lock poisoned")
                                })?;
                                file.seek(SeekFrom::Start(*offset))?;
                                file.read_exact(&mut compressed)?;
                            }
                            let raw =
                                decode_aux_section(&compressed, entry.raw_bytes, &entry.sha256)?;
                            validate_aux_raw(entry, &raw)
                        })();
                        completed.push((index, result));
                    }
                    completed
                })
            })
            .collect::<Vec<_>>();
        let mut completed = Vec::with_capacity(indexed.len());
        for handle in handles {
            completed.extend(
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("corpus-aux verify worker panicked"))?,
            );
        }
        Ok(completed)
    })?;
    completed.sort_unstable_by_key(|(index, _result)| *index);
    for (_index, result) in completed {
        result?;
    }
    Ok(())
}

impl PackedAux {
    /// Open and fully verify every frame without retaining the decoded corpus.
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_with_workers(path, 1)
    }

    /// Open and fully verify frames with bounded parallel decode/validation.
    pub fn open_with_workers(path: &Path, workers: usize) -> Result<Self> {
        if !(1..=MAX_AUX_WORKERS).contains(&workers) {
            bail!("corpus-aux workers must be in 1..={MAX_AUX_WORKERS}");
        }
        let mut file = File::open(path).with_context(|| format!("read {}", path.display()))?;
        let physical_len = file.metadata()?.len();
        if physical_len > MAX_AUX_FILE_BYTES {
            bail!("corpus-aux exceeds documented file-size limit");
        }
        let mut header = [0_u8; 12];
        file.read_exact(&mut header)
            .context("truncated corpus-aux header")?;
        if &header[..8] != AUX_MAGIC {
            bail!("bad corpus-aux magic");
        }
        let manifest_len = u32::from_le_bytes(header[8..].try_into()?) as u64;
        if manifest_len > MAX_AUX_MANIFEST_BYTES {
            bail!("corpus-aux manifest exceeds documented size limit");
        }
        let mut manifest_json = allocate(manifest_len as usize, "corpus-aux manifest")?;
        file.read_exact(&mut manifest_json)
            .context("truncated corpus-aux manifest")?;
        let manifest: AuxManifest = serde_json::from_slice(&manifest_json)?;
        validate_aux_manifest(&manifest, manifest_len, physical_len)?;

        let mut offset = 12_u64 + manifest_len;
        let mut entries = HashMap::with_capacity(manifest.entries.len());
        let mut indexed = Vec::with_capacity(manifest.entries.len());
        for entry in &manifest.entries {
            entries.insert((entry.kind.clone(), entry.shard), (offset, entry.clone()));
            indexed.push((offset, entry.clone()));
            offset += entry.compressed_bytes;
        }
        let file = Mutex::new(file);
        verify_aux_entries(&file, &indexed, workers)?;
        let file = file
            .into_inner()
            .map_err(|_| anyhow::anyhow!("corpus-aux file lock poisoned"))?;
        Ok(Self {
            manifest,
            file,
            entries,
            cache: AuxCache::new(AUX_CACHE_BUDGET_BYTES),
        })
    }

    pub(super) fn decode(&mut self, key: &AuxKey) -> Result<Vec<u8>> {
        let (kind, shard) = key;
        let (offset, entry) = self
            .entries
            .get(key)
            .cloned()
            .with_context(|| format!("missing corpus-aux {kind} shard {shard}"))?;
        self.file.seek(SeekFrom::Start(offset))?;
        let compressed_len = usize::try_from(entry.compressed_bytes)?;
        let mut compressed = allocate(compressed_len, "corpus-aux compressed entry")?;
        self.file.read_exact(&mut compressed)?;
        decode_aux_section(&compressed, entry.raw_bytes, &entry.sha256)
    }

    pub(super) fn decode_for_cache(&mut self, key: &AuxKey) -> Result<(Vec<u8>, u64)> {
        let (kind, shard) = key;
        let weight = self
            .entries
            .get(key)
            .with_context(|| format!("missing corpus-aux {kind} shard {shard}"))?
            .1
            .raw_bytes;
        self.cache.reserve(weight);
        Ok((self.decode(key)?, weight))
    }

    pub(super) fn bytes(&mut self, kind: &str, shard: u32) -> Result<&[u8]> {
        let key = (kind.to_owned(), shard);
        if !self.cache.touch(&key) {
            let (raw, weight) = self.decode_for_cache(&key)?;
            self.cache
                .insert(key.clone(), AuxCacheValue::Bytes(raw), weight);
        }
        match self.cache.get(&key) {
            Some(AuxCacheValue::Bytes(raw)) => Ok(raw),
            _ => bail!("corpus-aux cache type mismatch"),
        }
    }

    pub fn text(&mut self, kind: &str, shard: u32, offset: u64, len: u64) -> Result<&str> {
        if !matches!(kind, "ptx" | "src") {
            bail!("corpus-aux slice kind must be ptx or src");
        }
        let offset = usize::try_from(offset).context("corpus-aux slice offset too large")?;
        let end = offset
            .checked_add(usize::try_from(len).context("corpus-aux slice length too large")?)
            .context("corpus-aux slice overflow")?;
        std::str::from_utf8(
            self.bytes(kind, shard)?
                .get(offset..end)
                .context("corpus-aux slice is out of range")?,
        )
        .context("corpus-aux slice is not UTF-8")
    }

    pub fn map(&mut self, kind: &str, shard: u32, id: u32) -> Result<Option<serde_json::Value>> {
        if !matches!(kind, "linemap" | "srcmap") {
            bail!("corpus-aux map kind must be linemap or srcmap");
        }
        let key = (kind.to_owned(), shard);
        if !self.cache.touch(&key) {
            let (raw, weight) = self.decode_for_cache(&key)?;
            let value: serde_json::Value = serde_json::from_slice(&raw)?;
            let serde_json::Value::Object(map) = value else {
                bail!("corpus-aux map is not an object");
            };
            drop(raw);
            self.cache
                .insert(key.clone(), AuxCacheValue::Map(map), weight);
        }
        match self.cache.get(&key) {
            Some(AuxCacheValue::Map(map)) => Ok(map.get(&id.to_string()).cloned()),
            _ => bail!("corpus-aux cache type mismatch"),
        }
    }
}

#[derive(Clone, Eq, PartialEq)]
pub(super) struct SourceIdentity {
    pub(super) len: u64,
    pub(super) modified: Option<std::time::SystemTime>,
    #[cfg(unix)]
    pub(super) dev: u64,
    #[cfg(unix)]
    pub(super) ino: u64,
}

pub(super) fn source_identity(path: &Path) -> Result<SourceIdentity> {
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.file_type().is_file() {
        bail!("corpus source is not a regular file: {}", path.display());
    }
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;
    Ok(SourceIdentity {
        len: metadata.len(),
        modified: metadata.modified().ok(),
        #[cfg(unix)]
        dev: metadata.dev(),
        #[cfg(unix)]
        ino: metadata.ino(),
    })
}

pub(super) struct AuxSource {
    pub(super) kind: &'static str,
    pub(super) shard: u32,
    pub(super) path: PathBuf,
    pub(super) identity: SourceIdentity,
}

pub(super) fn aux_sources(root: &Path) -> Result<Vec<AuxSource>> {
    let mut sources = Vec::new();
    for (kind, extension) in AUX_KINDS {
        let directory = root.join(kind);
        if !directory.exists() {
            continue;
        }
        let mut shards = Vec::new();
        for item in fs::read_dir(&directory)? {
            let path = item?.path();
            let name = path
                .file_name()
                .and_then(|name| name.to_str())
                .context("corpus-aux filename is not UTF-8")?;
            let suffix = format!(".{extension}");
            let stem = name
                .strip_suffix(&suffix)
                .with_context(|| format!("unexpected corpus-aux file {}", path.display()))?;
            let shard = stem
                .parse::<u32>()
                .with_context(|| format!("invalid corpus-aux shard {}", path.display()))?;
            if format!("{shard:02}.{extension}") != name {
                bail!("non-canonical corpus-aux shard name {}", path.display());
            }
            shards.push((shard, path));
        }
        shards.sort_by_key(|(shard, _)| *shard);
        for pair in shards.windows(2) {
            if pair[0].0 == pair[1].0 {
                bail!("duplicate corpus-aux {kind} shard {}", pair[0].0);
            }
        }
        for (shard, path) in shards {
            let identity = source_identity(&path)?;
            if identity.len > MAX_AUX_ENTRY_RAW_BYTES {
                bail!(
                    "corpus-aux source exceeds format limits: {}",
                    path.display()
                );
            }
            sources.push(AuxSource {
                kind,
                shard,
                path,
                identity,
            });
        }
    }
    if sources.is_empty() {
        bail!("no corpus auxiliary blobs found under {}", root.display());
    }
    Ok(sources)
}

pub(super) fn checked_aux_logical_bytes(lengths: impl IntoIterator<Item = u64>) -> Result<u64> {
    let bytes = lengths
        .into_iter()
        .try_fold(0_u64, u64::checked_add)
        .context("corpus-aux logical size overflow")?;
    if bytes > MAX_AUX_TOTAL_RAW_BYTES {
        bail!("corpus-aux logical size exceeds format limit");
    }
    Ok(bytes)
}

pub(super) fn canonical_destination(path: &Path) -> Result<PathBuf> {
    let parent = fs::canonicalize(path.parent().context("output has no parent")?)?;
    let name = path.file_name().context("output has no filename")?;
    Ok(if path.exists() {
        fs::canonicalize(path)?
    } else {
        parent.join(name)
    })
}

#[cfg(unix)]
pub(super) fn same_file(left: &Path, right: &Path) -> Result<bool> {
    use std::os::unix::fs::MetadataExt;
    if !left.exists() || !right.exists() {
        return Ok(false);
    }
    let (left, right) = (fs::metadata(left)?, fs::metadata(right)?);
    Ok(left.dev() == right.dev() && left.ino() == right.ino())
}

#[cfg(not(unix))]
pub(super) fn same_file(left: &Path, right: &Path) -> Result<bool> {
    Ok(left.exists() && right.exists() && fs::canonicalize(left)? == fs::canonicalize(right)?)
}

pub(super) fn validate_aux_output(
    root: &Path,
    output: &Path,
    kernels: &Path,
    sources: &[AuxSource],
) -> Result<()> {
    let destination = canonical_destination(output)?;
    for input in std::iter::once(kernels).chain(sources.iter().map(|source| source.path.as_path()))
    {
        if fs::canonicalize(input)? == destination || same_file(output, input)? {
            bail!("corpus-aux output aliases an input: {}", output.display());
        }
    }
    let parent = fs::canonicalize(output.parent().expect("destination parent checked"))?;
    if AUX_KINDS.iter().any(|(kind, _)| {
        fs::canonicalize(root.join(kind)).is_ok_and(|directory| parent.starts_with(directory))
    }) {
        bail!("corpus-aux output cannot be inside an input-kind directory");
    }
    Ok(())
}

/// Losslessly pack the legacy PTX, line-map, source, and source-map shards.
/// The original tree is never changed.
pub fn pack_aux(root: &Path, output: Option<&Path>, level: i32) -> Result<PathBuf> {
    pack_aux_with_window(root, output, level, DEFAULT_WINDOW_LOG)
}

/// As [`pack_aux`], with an explicit bounded zstd window log.
pub fn pack_aux_with_window(
    root: &Path,
    output: Option<&Path>,
    level: i32,
    window_log: u32,
) -> Result<PathBuf> {
    pack_aux_with_window_and_workers(root, output, level, window_log, 1)
}

/// As [`pack_aux_with_window`], compressing independent frames concurrently.
/// Output remains deterministic because frames are assembled in source order.
pub fn pack_aux_with_window_and_workers(
    root: &Path,
    output: Option<&Path>,
    level: i32,
    window_log: u32,
    workers: usize,
) -> Result<PathBuf> {
    if !(1..=MAX_AUX_WORKERS).contains(&workers) {
        bail!("corpus-aux workers must be in 1..={MAX_AUX_WORKERS}");
    }
    let output = output
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join(AUX_DEFAULT_NAME));
    fs::create_dir_all(output.parent().context("output has no parent")?)?;
    let kernels_path = root.join("kernels.jsonl");
    let kernels_sha256 = hash_file(&kernels_path)?;
    let sources = aux_sources(root)?;
    let logical_bytes =
        checked_aux_logical_bytes(sources.iter().map(|source| source.identity.len))?;
    validate_aux_output(root, &output, &kernels_path, &sources)?;
    let mut scratch = Scratch(Vec::new());
    let mut sections = Vec::with_capacity(sources.len());
    for source in &sources {
        sections.push(scratch.add(temp_path(
            &output,
            &format!("{}.{}.zst", source.kind, source.shard),
        )?));
    }
    let workers = workers.min(sources.len());
    let source_count = sources.len();
    let source_refs = &sources;
    let section_refs = &sections;
    let next_source = AtomicUsize::new(0);
    let entries = std::thread::scope(|scope| -> Result<Vec<AuxEntry>> {
        let handles = (0..workers)
            .map(|_| {
                let next_source = &next_source;
                scope.spawn(move || -> Result<Vec<(usize, AuxEntry)>> {
                    let mut completed = Vec::new();
                    loop {
                        let index = next_source.fetch_add(1, Ordering::Relaxed);
                        if index >= source_count {
                            break;
                        }
                        let source = &source_refs[index];
                        let sha256 =
                            compress(&source.path, &section_refs[index], level, window_log, 1)?;
                        completed.push((
                            index,
                            AuxEntry {
                                kind: source.kind.to_owned(),
                                shard: source.shard,
                                raw_bytes: source.identity.len,
                                compressed_bytes: fs::metadata(&section_refs[index])?.len(),
                                sha256,
                            },
                        ));
                    }
                    Ok(completed)
                })
            })
            .collect::<Vec<_>>();
        let mut indexed = Vec::with_capacity(source_count);
        for handle in handles {
            indexed.extend(
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("corpus-aux compression worker panicked"))??,
            );
        }
        indexed.sort_unstable_by_key(|(index, _)| *index);
        Ok(indexed.into_iter().map(|(_, entry)| entry).collect())
    })?;
    let manifest = AuxManifest {
        format: AUX_FORMAT.to_owned(),
        version: AUX_VERSION,
        kernels_sha256,
        logical_bytes,
        logical_sha256: aux_logical_sha(&entries),
        entries,
    };
    let manifest_json = serde_json::to_vec(&manifest)?;
    let manifest_len =
        u32::try_from(manifest_json.len()).context("corpus-aux manifest too large")?;
    let staged = scratch.add(temp_path(&output, "staged")?);
    let mut out = BufWriter::new(create_new(&staged)?);
    out.write_all(AUX_MAGIC)?;
    out.write_all(&manifest_len.to_le_bytes())?;
    out.write_all(&manifest_json)?;
    for section in sections {
        std::io::copy(&mut BufReader::new(File::open(section)?), &mut out)?;
    }
    out.flush()?;
    out.get_ref().sync_all()?;
    PackedAux::open_with_workers(&staged, workers).context("verify staged corpus-aux")?;
    for source in &sources {
        if source_identity(&source.path)? != source.identity {
            bail!(
                "corpus-aux source changed while packing: {}",
                source.path.display()
            );
        }
    }
    fs::rename(&staged, &output).with_context(|| format!("publish {}", output.display()))?;
    File::open(output.parent().expect("output parent checked"))?.sync_all()?;
    Ok(output)
}
