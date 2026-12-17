//! Writing a `search.v3` index: hashing, ID streams and zstd sections.

use super::*;

pub(super) fn hash_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub(super) fn hash_file(path: &Path) -> Result<String> {
    let mut input = BufReader::new(File::open(path)?);
    let mut hash = Sha256::new();
    let mut buffer = [0; 64 << 10];
    loop {
        let count = input.read(&mut buffer)?;
        if count == 0 {
            return Ok(finish_hash(hash));
        }
        hash.update(&buffer[..count]);
    }
}

pub(super) fn finish_hash(hash: Sha256) -> String {
    format!("{:x}", hash.finalize())
}

pub(super) fn write_u24(mut out: impl Write, value: u32) -> Result<()> {
    if value >= 1 << 24 {
        bail!("dictionary id {value} does not fit u24");
    }
    out.write_all(&value.to_le_bytes()[..3])?;
    Ok(())
}

pub(super) fn write_id(mut out: impl Write, value: u32, width: u8) -> Result<()> {
    match width {
        3 => write_u24(out, value),
        4 => {
            out.write_all(&value.to_le_bytes())?;
            Ok(())
        }
        _ => bail!("invalid id width {width}"),
    }
}

pub(super) fn ensure_limit(field: &str, value: u64, limit: u64) -> Result<()> {
    if value > limit {
        bail!("corpus-index {field}={value} exceeds format limit {limit}");
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn remap_ids(
    mut input: impl Read,
    mut output: impl Write,
    count: u64,
    width: u8,
    remap: &[u32],
) -> Result<()> {
    let mut raw = [0_u8; 4];
    for _ in 0..count {
        input.read_exact(&mut raw)?;
        let id = remap
            .get(u32::from_le_bytes(raw) as usize)
            .context("temporary dictionary id out of range")?;
        write_id(&mut output, *id, width)?;
    }
    if input.read(&mut raw[..1])? != 0 {
        bail!("temporary id stream has trailing bytes");
    }
    Ok(())
}

pub(super) fn remap_ids_parallel(
    input: &Path,
    output: &Path,
    count: u64,
    width: u8,
    remap: &[u32],
    workers: usize,
) -> Result<()> {
    let input_bytes = count.checked_mul(4).context("temporary id size overflow")?;
    if fs::metadata(input)?.len() != input_bytes {
        bail!("temporary id stream has the wrong size");
    }
    let output_bytes = count
        .checked_mul(width as u64)
        .context("remapped id size overflow")?;
    let output_file = create_new(output)?;
    output_file.set_len(output_bytes)?;
    drop(output_file);
    if count == 0 {
        return Ok(());
    }

    let worker_count = workers.min(usize::try_from(count).unwrap_or(usize::MAX));
    std::thread::scope(|scope| -> Result<()> {
        let handles = (0..worker_count)
            .map(|worker| {
                scope.spawn(move || -> Result<()> {
                    let start = count * worker as u64 / worker_count as u64;
                    let end = count * (worker + 1) as u64 / worker_count as u64;
                    let mut input = BufReader::new(File::open(input)?);
                    input.seek(SeekFrom::Start(start * 4))?;
                    let mut output = BufWriter::new(OpenOptions::new().write(true).open(output)?);
                    output.seek(SeekFrom::Start(start * width as u64))?;
                    let mut raw = [0_u8; 4];
                    for _ in start..end {
                        input.read_exact(&mut raw)?;
                        let id = remap
                            .get(u32::from_le_bytes(raw) as usize)
                            .context("temporary dictionary id out of range")?;
                        write_id(&mut output, *id, width)?;
                    }
                    output.flush()?;
                    Ok(())
                })
            })
            .collect::<Vec<_>>();
        for handle in handles {
            handle
                .join()
                .map_err(|_| anyhow::anyhow!("corpus-index remap worker panicked"))??;
        }
        Ok(())
    })?;
    File::open(output)?.sync_all()?;
    Ok(())
}

pub(super) fn read_u24(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], 0])
}

pub(super) fn temp_path(output: &Path, tag: &str) -> Result<PathBuf> {
    let parent = output.parent().context("output has no parent")?;
    let name = output
        .file_name()
        .and_then(|s| s.to_str())
        .context("output filename is not UTF-8")?;
    Ok(parent.join(format!(".{name}.{tag}.{}", std::process::id())))
}

pub(super) fn create_new(path: &Path) -> Result<File> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("create {}", path.display()))
}

pub(super) fn encoder<W: Write>(
    output: W,
    level: i32,
    window_log: u32,
    raw_len: u64,
    workers: usize,
) -> Result<zstd::Encoder<'static, W>> {
    if !(MIN_WINDOW_LOG..=DEFAULT_WINDOW_LOG).contains(&window_log) {
        bail!("zstd window log must be in {MIN_WINDOW_LOG}..={DEFAULT_WINDOW_LOG}");
    }
    let mut encoder = zstd::stream::write::Encoder::new(output, level)?;
    encoder.long_distance_matching(true)?;
    encoder.window_log(window_log)?;
    encoder.include_checksum(true)?;
    encoder.set_pledged_src_size(Some(raw_len))?;
    if workers > 1 {
        encoder.multithread(u32::try_from(workers).context("too many zstd workers")?)?;
    }
    Ok(encoder)
}

pub(super) struct HashingReader<R> {
    pub(super) inner: R,
    pub(super) hash: Sha256,
}

impl<R: Read> Read for HashingReader<R> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        let count = self.inner.read(buffer)?;
        self.hash.update(&buffer[..count]);
        Ok(count)
    }
}

pub(super) fn compress(
    raw: &Path,
    compressed: &Path,
    level: i32,
    window_log: u32,
    workers: usize,
) -> Result<String> {
    let input = BufReader::new(File::open(raw)?);
    let output = BufWriter::new(create_new(compressed)?);
    let raw_len = input.get_ref().metadata()?.len();
    let mut input = HashingReader {
        inner: input,
        hash: Sha256::new(),
    };
    let mut encoder = encoder(output, level, window_log, raw_len, workers)?;
    std::io::copy(&mut input, &mut encoder)?;
    let mut output = encoder.finish()?;
    output.flush()?;
    output.get_ref().sync_all()?;
    Ok(finish_hash(input.hash))
}

pub(super) fn index_compression_workers(sections: &[(&Path, &Path); 3], workers: usize) -> Result<[usize; 3]> {
    let lengths = (*sections)
        .map(|(raw, _compressed)| fs::metadata(raw).map(|meta| meta.len()))
        .into_iter()
        .collect::<std::io::Result<Vec<_>>>()?;
    let total_workers = workers.max(3);
    let mut assigned = [1_usize; 3];
    let mut remaining = total_workers - 3;
    let total_bytes = lengths.iter().sum::<u64>();
    if total_bytes == 0 {
        while remaining > 0 {
            assigned[remaining % assigned.len()] += 1;
            remaining -= 1;
        }
        return Ok(assigned);
    }
    while remaining > 0 {
        let index = (0..assigned.len())
            .max_by_key(|index| lengths[*index] / assigned[*index] as u64)
            .expect("three sections");
        assigned[index] += 1;
        remaining -= 1;
    }
    Ok(assigned)
}

pub(super) fn compress_index_sections(
    sections: [(&Path, &Path); 3],
    level: i32,
    window_log: u32,
    workers: usize,
) -> Result<[String; 3]> {
    let worker_counts = index_compression_workers(&sections, workers)?;
    std::thread::scope(|scope| {
        let handles =
            sections
                .into_iter()
                .zip(worker_counts)
                .map(|((raw, compressed), workers)| {
                    scope.spawn(move || compress(raw, compressed, level, window_log, workers))
                });
        let mut hashes = Vec::with_capacity(3);
        for handle in handles {
            hashes.push(
                handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("corpus-index compression worker panicked"))??,
            );
        }
        hashes
            .try_into()
            .map_err(|_| anyhow::anyhow!("missing corpus-index section hash"))
    })
}

pub(super) fn read_kernel_records(path: &Path) -> Result<Vec<KernelRecord>> {
    let file = BufReader::new(File::open(path)?);
    let mut records = Vec::new();
    for (line_no, line) in file.lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let record: KernelRecord = serde_json::from_str(&line)
            .with_context(|| format!("{}:{}", path.display(), line_no + 1))?;
        if record.id as usize != records.len() {
            bail!(
                "kernel ids are not dense: expected {}, got {}",
                records.len(),
                record.id
            );
        }
        records.push(record);
    }
    u32::try_from(records.len()).context("too many kernels")?;
    Ok(records)
}

pub(super) fn update_logical_sass(hash: &mut Sha256, addr: u64, text: &str) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut digits = [b'0'; 16];
    let mut value = addr;
    let mut start = digits.len();
    loop {
        start -= 1;
        digits[start] = HEX[(value & 0xf) as usize];
        value >>= 4;
        if value == 0 {
            break;
        }
    }
    hash.update(&digits[start.min(digits.len() - 4)..]);
    hash.update(b"\t");
    hash.update(text.as_bytes());
    hash.update(b"\n");
}

/// Convert an existing v1 corpus search index into one deterministic v3 file.
/// The output is fully verified before an atomic same-directory rename.
pub fn pack(root: &Path, output: Option<&Path>, level: i32) -> Result<PathBuf> {
    pack_with_window(root, output, level, DEFAULT_WINDOW_LOG)
}

/// As [`pack`], with an explicit bounded zstd window log.
pub fn pack_with_window(
    root: &Path,
    output: Option<&Path>,
    level: i32,
    window_log: u32,
) -> Result<PathBuf> {
    pack_with_window_and_workers(root, output, level, window_log, 1, 1)
}

/// As [`pack_with_window`], with bounded worker budgets for input scanning,
/// dictionary construction, remapping, compression, and staged verification.
pub fn pack_with_window_and_workers(
    root: &Path,
    output: Option<&Path>,
    level: i32,
    window_log: u32,
    workers: usize,
    zstd_workers: usize,
) -> Result<PathBuf> {
    if !(1..=MAX_PACK_WORKERS).contains(&workers) {
        bail!("corpus-index workers must be in 1..={MAX_PACK_WORKERS}");
    }
    if !(1..=MAX_PACK_WORKERS).contains(&zstd_workers) {
        bail!("corpus-index zstd workers must be in 1..={MAX_PACK_WORKERS}");
    }
    let output = output
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join(DEFAULT_NAME));
    fs::create_dir_all(output.parent().context("output has no parent")?)?;

    let kernels_path = root.join("kernels.jsonl");
    let kernels_identity = source_identity(&kernels_path)?;
    let records = read_kernel_records(&kernels_path)?;
    let kernels_bytes = fs::read(&kernels_path)?;
    let index_path = root.join("index.tsv");
    let index_identity = source_identity(&index_path)?;
    let mut scratch = Scratch(Vec::new());
    let dict_raw = scratch.add(temp_path(&output, "dictionary.raw")?);
    let ids32_raw = scratch.add(temp_path(&output, "ids32.raw")?);
    let ids_raw = scratch.add(temp_path(&output, "ids.raw")?);
    let bounds_raw = scratch.add(temp_path(&output, "boundaries.raw")?);
    let dict_zst = scratch.add(temp_path(&output, "dictionary.zst")?);
    let ids_zst = scratch.add(temp_path(&output, "ids.zst")?);
    let bounds_zst = scratch.add(temp_path(&output, "boundaries.zst")?);
    let staged = scratch.add(temp_path(&output, "staged")?);

    let scan = if workers == 1 {
        scan_pack_inputs_serial(root, &records, &index_path, &ids32_raw)?
    } else {
        scan_pack_inputs_parallel(root, &records, &index_path, &ids32_raw, workers)?
    };
    let PackScan {
        mut entries,
        boundaries,
        instructions,
        index_sha256,
        logical_sass_sha256,
        sass_identities,
    } = scan;
    let dictionary_entries = u32::try_from(entries.len())?;
    ensure_limit(
        "dictionary_entries",
        dictionary_entries as u64,
        MAX_DICTIONARY_ENTRIES as u64,
    )?;
    ensure_limit("kernels", records.len() as u64, MAX_KERNELS as u64)?;
    ensure_limit("instructions", instructions, MAX_INSTRUCTIONS)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .context("build corpus-index worker pool")?;
    pool.install(|| {
        entries.par_sort_unstable_by(|left, right| left.0.as_bytes().cmp(right.0.as_bytes()))
    });
    drop(pool);
    let mut remap = vec![0_u32; entries.len()];
    let mut dict_out = BufWriter::new(create_new(&dict_raw)?);
    for (new_id, (text, old_id)) in entries.iter().enumerate() {
        let len = u32::try_from(text.len()).context("SASS line too long")?;
        dict_out.write_all(&len.to_le_bytes())?;
        dict_out.write_all(text.as_bytes())?;
        remap[*old_id as usize] = u32::try_from(new_id)?;
    }
    dict_out.flush()?;

    let id_width = if dictionary_entries <= 1 << 24 { 3 } else { 4 };
    remap_ids_parallel(
        &ids32_raw,
        &ids_raw,
        instructions,
        id_width,
        &remap,
        workers,
    )?;

    let mut bounds_out = BufWriter::new(create_new(&bounds_raw)?);
    for boundary in boundaries {
        bounds_out.write_all(&boundary.to_le_bytes())?;
    }
    bounds_out.flush()?;

    let dictionary_raw_bytes = fs::metadata(&dict_raw)?.len();
    let ids_raw_bytes = fs::metadata(&ids_raw)?.len();
    let boundaries_raw_bytes = fs::metadata(&bounds_raw)?.len();
    ensure_limit(
        "dictionary_raw_bytes",
        dictionary_raw_bytes,
        MAX_DICTIONARY_RAW_BYTES,
    )?;
    ensure_limit("ids_raw_bytes", ids_raw_bytes, MAX_IDS_RAW_BYTES)?;
    ensure_limit(
        "boundaries_raw_bytes",
        boundaries_raw_bytes,
        MAX_BOUNDARIES_RAW_BYTES,
    )?;

    let section_hashes = compress_index_sections(
        [
            (&dict_raw, &dict_zst),
            (&ids_raw, &ids_zst),
            (&bounds_raw, &bounds_zst),
        ],
        level,
        window_log,
        zstd_workers,
    )?;
    let manifest = Manifest {
        format: FORMAT.to_owned(),
        version: VERSION,
        id_width,
        dictionary_entries,
        kernels: u32::try_from(records.len())?,
        instructions,
        dictionary_raw_bytes,
        ids_raw_bytes,
        boundaries_raw_bytes,
        dictionary_compressed_bytes: fs::metadata(&dict_zst)?.len(),
        ids_compressed_bytes: fs::metadata(&ids_zst)?.len(),
        boundaries_compressed_bytes: fs::metadata(&bounds_zst)?.len(),
        dictionary_sha256: section_hashes[0].clone(),
        ids_sha256: section_hashes[1].clone(),
        boundaries_sha256: section_hashes[2].clone(),
        index_sha256,
        logical_sass_sha256,
        kernels_sha256: hash_hex(&kernels_bytes),
    };
    let manifest_json = serde_json::to_vec(&manifest)?;
    let manifest_len = u32::try_from(manifest_json.len()).context("manifest too large")?;
    let mut out = BufWriter::new(create_new(&staged)?);
    out.write_all(MAGIC)?;
    out.write_all(&manifest_len.to_le_bytes())?;
    out.write_all(&manifest_json)?;
    for section in [&dict_zst, &ids_zst, &bounds_zst] {
        std::io::copy(&mut BufReader::new(File::open(section)?), &mut out)?;
    }
    out.flush()?;
    out.get_ref().sync_all()?;

    PackedIndex::verify_with_workers(&staged, workers).context("verify staged v3 index")?;
    if source_identity(&kernels_path)? != kernels_identity
        || source_identity(&index_path)? != index_identity
    {
        bail!("corpus-index inputs changed while packing");
    }
    for (_shard, (path, identity)) in &sass_identities {
        if source_identity(path)? != *identity {
            bail!(
                "corpus-index input changed while packing: {}",
                path.display()
            );
        }
    }
    fs::rename(&staged, &output).with_context(|| format!("publish {}", output.display()))?;
    File::open(output.parent().expect("output parent checked"))?.sync_all()?;
    Ok(output)
}
