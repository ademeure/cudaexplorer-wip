//! Parallel scan of the pack inputs into one shared dictionary.

use super::*;

pub(super) struct PackScan {
    pub(super) entries: Vec<(String, u32)>,
    pub(super) boundaries: Vec<u64>,
    pub(super) instructions: u64,
    pub(super) index_sha256: String,
    pub(super) logical_sass_sha256: String,
    pub(super) sass_identities: HashMap<u32, (PathBuf, SourceIdentity)>,
}

pub(super) fn scan_pack_inputs_serial(
    root: &Path,
    records: &[KernelRecord],
    index_path: &Path,
    ids32_raw: &Path,
) -> Result<PackScan> {
    let mut index = BufReader::new(File::open(index_path)?);
    let mut dictionary = AHashMap::<String, u32>::new();
    let mut ids32_out = BufWriter::new(create_new(ids32_raw)?);
    let mut boundaries = Vec::with_capacity(records.len() + 1);
    let mut instructions = 0_u64;
    let mut index_hash = Sha256::new();
    let mut sass_hash = Sha256::new();
    let mut index_line = Vec::new();
    let mut sass_files = HashMap::<u32, (File, u64)>::new();
    let mut sass_identities = HashMap::<u32, (PathBuf, SourceIdentity)>::new();
    let mut sass_block = Vec::new();

    for record in records {
        boundaries.push(instructions);
        let sass_path = root.join("sass").join(format!("{:02}.txt", record.shard));
        if !sass_identities.contains_key(&record.shard) {
            sass_identities.insert(
                record.shard,
                (sass_path.clone(), source_identity(&sass_path)?),
            );
        }
        if !sass_files.contains_key(&record.shard) {
            if sass_files.len() >= MAX_SASS_SHARD_HANDLES {
                sass_files.clear();
            }
            sass_files.insert(
                record.shard,
                (
                    File::open(&sass_path)
                        .with_context(|| format!("open {}", sass_path.display()))?,
                    0,
                ),
            );
        }
        let (sass_file, position) = sass_files
            .get_mut(&record.shard)
            .expect("SASS shard was just opened");
        if *position != record.s_off {
            sass_file.seek(SeekFrom::Start(record.s_off))?;
        }
        let block_len = usize::try_from(record.s_len).context("SASS block too large")?;
        sass_block.resize(block_len, 0);
        sass_file.read_exact(&mut sass_block)?;
        *position = record
            .s_off
            .checked_add(record.s_len)
            .context("SASS shard offset overflow")?;
        let block = std::str::from_utf8(&sass_block)
            .with_context(|| format!("kernel {} SASS is not UTF-8", record.id))?;
        if !block.is_empty() && !block.ends_with('\n') {
            bail!("kernel {} SASS block lacks a final newline", record.id);
        }

        let mut rows = 0_u64;
        for line in block.lines() {
            let (addr, text) = line
                .split_once('\t')
                .with_context(|| format!("kernel {} has malformed SASS row", record.id))?;
            let addr = u64::from_str_radix(addr, 16)
                .with_context(|| format!("kernel {} has bad address", record.id))?;
            let expected = rows.checked_mul(16).context("address overflow")?;
            if addr != expected {
                bail!(
                    "kernel {} row {} address is {addr:#x}, expected {expected:#x}; cannot omit addresses losslessly",
                    record.id,
                    rows
                );
            }

            index_line.clear();
            if index.read_until(b'\n', &mut index_line)? == 0 {
                bail!("index.tsv ends inside kernel {}", record.id);
            }
            if !index_line.ends_with(b"\n") {
                bail!("index.tsv lacks a final newline");
            }
            let tab = index_line
                .iter()
                .position(|b| *b == b'\t')
                .context("index.tsv row lacks a tab")?;
            let kid = std::str::from_utf8(&index_line[..tab])?.parse::<u32>()?;
            let indexed_text = std::str::from_utf8(&index_line[tab + 1..index_line.len() - 1])?;
            if kid != record.id || indexed_text != text {
                bail!(
                    "index.tsv and SASS disagree at kernel {} row {}",
                    record.id,
                    rows
                );
            }
            index_hash.update(&index_line);
            update_logical_sass(&mut sass_hash, addr, text);

            let id = if let Some(id) = dictionary.get(text) {
                *id
            } else {
                let id = u32::try_from(dictionary.len()).context("too many dictionary entries")?;
                dictionary.insert(text.to_owned(), id);
                id
            };
            ids32_out.write_all(&id.to_le_bytes())?;
            rows += 1;
            instructions += 1;
        }
        if rows != record.n_sass {
            bail!(
                "kernel {} declares {} instructions but contains {rows}",
                record.id,
                record.n_sass
            );
        }
    }
    boundaries.push(instructions);
    if index.read_until(b'\n', &mut index_line)? != 0 {
        bail!("index.tsv has rows beyond the last kernel");
    }
    ids32_out.flush()?;
    ids32_out.get_ref().sync_all()?;

    Ok(PackScan {
        entries: dictionary.into_iter().collect(),
        boundaries,
        instructions,
        index_sha256: finish_hash(index_hash),
        logical_sass_sha256: finish_hash(sass_hash),
        sass_identities,
    })
}

#[derive(Clone, Copy)]
pub(super) struct PackRange {
    pub(super) record_start: usize,
    pub(super) record_end: usize,
    pub(super) row_start: u64,
    pub(super) row_end: u64,
    pub(super) index_start: u64,
    pub(super) index_end: u64,
}

pub(super) struct SharedDictionary {
    pub(super) shards: Vec<Mutex<hashbrown::HashMap<String, u32, AHashRandomState>>>,
    pub(super) hash_builder: AHashRandomState,
    pub(super) next_id: AtomicUsize,
}

impl SharedDictionary {
    pub(super) fn new(workers: usize) -> Self {
        let shard_count = workers
            .saturating_mul(8)
            .next_power_of_two()
            .clamp(64, 4096);
        let hash_builder = AHashRandomState::new();
        Self {
            shards: (0..shard_count)
                .map(|_| Mutex::new(hashbrown::HashMap::with_hasher(hash_builder.clone())))
                .collect(),
            hash_builder,
            next_id: AtomicUsize::new(0),
        }
    }

    pub(super) fn id(&self, text: &str) -> Result<u32> {
        // The shard hash and temporary ID are deliberately not format state:
        // the lexical dictionary sort below deterministically remaps every ID.
        let hash = self.hash_builder.hash_one(text);
        let shard = hash as usize & (self.shards.len() - 1);
        let mut entries = self.shards[shard]
            .lock()
            .map_err(|_| anyhow::anyhow!("corpus-index dictionary shard lock poisoned"))?;
        match entries
            .raw_entry_mut()
            .from_hash(hash, |existing| existing == text)
        {
            RawEntryMut::Occupied(entry) => Ok(*entry.get()),
            RawEntryMut::Vacant(entry) => {
                let id = u32::try_from(self.next_id.fetch_add(1, Ordering::Relaxed))
                    .context("too many dictionary entries")?;
                entry.insert_hashed_nocheck(hash, text.to_owned(), id);
                Ok(id)
            }
        }
    }

    pub(super) fn into_entries(self) -> Result<Vec<(String, u32)>> {
        let mut entries = Vec::with_capacity(self.next_id.load(Ordering::Relaxed));
        for shard in self.shards {
            entries.extend(
                shard
                    .into_inner()
                    .map_err(|_| anyhow::anyhow!("corpus-index dictionary shard lock poisoned"))?,
            );
        }
        Ok(entries)
    }
}

pub(super) fn declared_boundaries(records: &[KernelRecord]) -> Result<Vec<u64>> {
    let mut boundaries = Vec::with_capacity(records.len() + 1);
    let mut instructions = 0_u64;
    for record in records {
        boundaries.push(instructions);
        instructions = instructions
            .checked_add(record.n_sass)
            .context("instruction count overflow")?;
    }
    boundaries.push(instructions);
    ensure_limit("instructions", instructions, MAX_INSTRUCTIONS)?;
    Ok(boundaries)
}

pub(super) fn balanced_record_ranges(boundaries: &[u64], workers: usize) -> Vec<PackRange> {
    let record_count = boundaries.len().saturating_sub(1);
    if record_count == 0 {
        return Vec::new();
    }
    let task_count = record_count.min(workers.saturating_mul(8).max(1));
    let total = *boundaries.last().expect("one terminal boundary");
    let mut starts = Vec::with_capacity(task_count + 1);
    starts.push(0);
    for part in 1..task_count {
        let target = total * part as u64 / task_count as u64;
        let candidate = boundaries.partition_point(|value| *value < target);
        let minimum = starts.last().copied().expect("initial start") + 1;
        let maximum = record_count - (task_count - part);
        starts.push(candidate.clamp(minimum, maximum));
    }
    starts.push(record_count);
    starts
        .windows(2)
        .map(|pair| PackRange {
            record_start: pair[0],
            record_end: pair[1],
            row_start: boundaries[pair[0]],
            row_end: boundaries[pair[1]],
            index_start: 0,
            index_end: 0,
        })
        .collect()
}

pub(super) fn count_newlines(path: &Path, start: u64, end: u64) -> Result<u64> {
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(start))?;
    let mut input = file.take(end - start);
    let mut buffer = vec![0_u8; 1 << 20];
    let mut count = 0_u64;
    loop {
        let read = input.read(&mut buffer)?;
        if read == 0 {
            return Ok(count);
        }
        count += memchr_iter(b'\n', &buffer[..read]).count() as u64;
    }
}

pub(super) fn nth_newline_end(path: &Path, start: u64, end: u64, nth: u64) -> Result<u64> {
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(start))?;
    let mut input = file.take(end - start);
    let mut buffer = vec![0_u8; 1 << 20];
    let mut seen = 0_u64;
    let mut offset = start;
    loop {
        let read = input.read(&mut buffer)?;
        if read == 0 {
            bail!("index.tsv ends before declared instruction count");
        }
        for position in memchr_iter(b'\n', &buffer[..read]) {
            seen += 1;
            if seen == nth {
                return Ok(offset + position as u64 + 1);
            }
        }
        offset += read as u64;
    }
}

pub(super) fn index_row_offsets(
    pool: &rayon::ThreadPool,
    index_path: &Path,
    rows: &[u64],
    workers: usize,
) -> Result<Vec<u64>> {
    let file_len = fs::metadata(index_path)?.len();
    if file_len == 0 {
        if rows.iter().any(|row| *row != 0) {
            bail!("index.tsv ends before declared instruction count");
        }
        return Ok(vec![0; rows.len()]);
    }
    let chunk_count = usize::try_from(file_len)
        .unwrap_or(usize::MAX)
        .min(workers.saturating_mul(8).max(1));
    let chunks = (0..chunk_count)
        .map(|chunk| {
            (
                (u128::from(file_len) * chunk as u128 / chunk_count as u128) as u64,
                (u128::from(file_len) * (chunk + 1) as u128 / chunk_count as u128) as u64,
            )
        })
        .collect::<Vec<_>>();
    let counts = pool.install(|| {
        chunks
            .par_iter()
            .map(|(start, end)| count_newlines(index_path, *start, *end))
            .collect::<Result<Vec<_>>>()
    })?;
    let mut prefixes = Vec::with_capacity(counts.len() + 1);
    prefixes.push(0_u64);
    for count in counts {
        prefixes.push(prefixes.last().copied().unwrap() + count);
    }
    let expected = rows.last().copied().unwrap_or(0);
    match prefixes.last().copied().unwrap_or(0).cmp(&expected) {
        std::cmp::Ordering::Less => bail!("index.tsv ends before declared instruction count"),
        std::cmp::Ordering::Greater => bail!("index.tsv has rows beyond the last kernel"),
        std::cmp::Ordering::Equal => {}
    }
    let offsets = pool.install(|| {
        rows.par_iter()
            .map(|row| -> Result<u64> {
                if *row == 0 {
                    return Ok(0);
                }
                let chunk = prefixes[1..].partition_point(|end_rows| *end_rows < *row);
                nth_newline_end(
                    index_path,
                    chunks[chunk].0,
                    chunks[chunk].1,
                    *row - prefixes[chunk],
                )
            })
            .collect::<Result<Vec<_>>>()
    })?;
    if offsets.last().copied().unwrap_or(0) != file_len {
        bail!("index.tsv lacks a final newline");
    }
    Ok(offsets)
}

pub(super) fn sass_identities(
    root: &Path,
    records: &[KernelRecord],
) -> Result<HashMap<u32, (PathBuf, SourceIdentity)>> {
    let mut identities = HashMap::new();
    for record in records {
        if identities.contains_key(&record.shard) {
            continue;
        }
        let path = root.join("sass").join(format!("{:02}.txt", record.shard));
        identities.insert(record.shard, (path.clone(), source_identity(&path)?));
    }
    Ok(identities)
}

pub(super) fn hash_raw_sass_blocks(root: &Path, records: &[KernelRecord]) -> Result<String> {
    let mut hash = Sha256::new();
    let mut current: Option<(u32, File, u64)> = None;
    let mut block = Vec::new();
    for record in records {
        if current.as_ref().map(|entry| entry.0) != Some(record.shard) {
            let path = root.join("sass").join(format!("{:02}.txt", record.shard));
            current = Some((record.shard, File::open(&path)?, 0));
        }
        let (_, file, position) = current.as_mut().expect("SASS file opened");
        if *position != record.s_off {
            file.seek(SeekFrom::Start(record.s_off))?;
        }
        block.resize(
            usize::try_from(record.s_len).context("SASS block too large")?,
            0,
        );
        file.read_exact(&mut block)?;
        *position = record
            .s_off
            .checked_add(record.s_len)
            .context("SASS shard offset overflow")?;
        hash.update(&block);
    }
    Ok(finish_hash(hash))
}

pub(super) fn address_is_logical_bytes(address: &str, value: u64) -> bool {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut digits = [b'0'; 16];
    let mut value = value;
    let mut start = digits.len();
    loop {
        start -= 1;
        digits[start] = HEX[(value & 0xf) as usize];
        value >>= 4;
        if value == 0 {
            break;
        }
    }
    address.as_bytes() == &digits[start.min(digits.len() - 4)..]
}

pub(super) fn hash_logical_sass_blocks(root: &Path, records: &[KernelRecord]) -> Result<String> {
    let mut hash = Sha256::new();
    let mut current: Option<(u32, File, u64)> = None;
    let mut block = Vec::new();
    for record in records {
        if current.as_ref().map(|entry| entry.0) != Some(record.shard) {
            let path = root.join("sass").join(format!("{:02}.txt", record.shard));
            current = Some((record.shard, File::open(&path)?, 0));
        }
        let (_, file, position) = current.as_mut().expect("SASS file opened");
        if *position != record.s_off {
            file.seek(SeekFrom::Start(record.s_off))?;
        }
        block.resize(
            usize::try_from(record.s_len).context("SASS block too large")?,
            0,
        );
        file.read_exact(&mut block)?;
        *position = record
            .s_off
            .checked_add(record.s_len)
            .context("SASS shard offset overflow")?;
        let text = std::str::from_utf8(&block)?;
        for line in text.lines() {
            let (address, sass) = line.split_once('\t').context("malformed SASS row")?;
            update_logical_sass(&mut hash, u64::from_str_radix(address, 16)?, sass);
        }
    }
    Ok(finish_hash(hash))
}

pub(super) fn scan_pack_range(
    root: &Path,
    records: &[KernelRecord],
    index_path: &Path,
    ids32_raw: &Path,
    range: PackRange,
    dictionary: &SharedDictionary,
) -> Result<bool> {
    let mut index_file = File::open(index_path)?;
    index_file.seek(SeekFrom::Start(range.index_start))?;
    let mut index = BufReader::new(index_file.take(range.index_end - range.index_start));
    let mut ids = BufWriter::new(OpenOptions::new().write(true).open(ids32_raw)?);
    ids.seek(SeekFrom::Start(range.row_start * 4))?;
    let mut current: Option<(u32, File, u64)> = None;
    let mut sass_block = Vec::new();
    let mut index_line = Vec::new();
    let mut written = range.row_start;
    let mut canonical_logical = true;

    for record in &records[range.record_start..range.record_end] {
        if current.as_ref().map(|entry| entry.0) != Some(record.shard) {
            let path = root.join("sass").join(format!("{:02}.txt", record.shard));
            current = Some((
                record.shard,
                File::open(&path).with_context(|| format!("open {}", path.display()))?,
                0,
            ));
        }
        let (_, sass_file, position) = current.as_mut().expect("SASS file opened");
        if *position != record.s_off {
            sass_file.seek(SeekFrom::Start(record.s_off))?;
        }
        sass_block.resize(
            usize::try_from(record.s_len).context("SASS block too large")?,
            0,
        );
        sass_file.read_exact(&mut sass_block)?;
        *position = record
            .s_off
            .checked_add(record.s_len)
            .context("SASS shard offset overflow")?;
        let block = std::str::from_utf8(&sass_block)
            .with_context(|| format!("kernel {} SASS is not UTF-8", record.id))?;
        if !block.is_empty() && !block.ends_with('\n') {
            bail!("kernel {} SASS block lacks a final newline", record.id);
        }
        // `str::lines` normalizes CRLF to LF.  In that valid-but-unusual case
        // the raw shard bytes are not the logical SASS hash input.
        canonical_logical &= !sass_block.windows(2).any(|pair| pair == b"\r\n");
        let mut rows = 0_u64;
        for line in block.lines() {
            let (address, text) = line
                .split_once('\t')
                .with_context(|| format!("kernel {} has malformed SASS row", record.id))?;
            let address_value = u64::from_str_radix(address, 16)
                .with_context(|| format!("kernel {} has bad address", record.id))?;
            let expected = rows.checked_mul(16).context("address overflow")?;
            if address_value != expected {
                bail!(
                    "kernel {} row {} address is {address_value:#x}, expected {expected:#x}; cannot omit addresses losslessly",
                    record.id,
                    rows
                );
            }
            canonical_logical &= address_is_logical_bytes(address, expected);
            index_line.clear();
            if index.read_until(b'\n', &mut index_line)? == 0 {
                bail!("index.tsv ends inside kernel {}", record.id);
            }
            if !index_line.ends_with(b"\n") {
                bail!("index.tsv lacks a final newline");
            }
            let tab = index_line
                .iter()
                .position(|byte| *byte == b'\t')
                .context("index.tsv row lacks a tab")?;
            let kid = std::str::from_utf8(&index_line[..tab])?.parse::<u32>()?;
            let indexed_text = std::str::from_utf8(&index_line[tab + 1..index_line.len() - 1])?;
            if kid != record.id || indexed_text != text {
                bail!(
                    "index.tsv and SASS disagree at kernel {} row {}",
                    record.id,
                    rows
                );
            }
            ids.write_all(&dictionary.id(text)?.to_le_bytes())?;
            rows += 1;
            written += 1;
        }
        if rows != record.n_sass {
            bail!(
                "kernel {} declares {} instructions but contains {rows}",
                record.id,
                record.n_sass
            );
        }
    }
    if written != range.row_end || index.read_until(b'\n', &mut index_line)? != 0 {
        bail!("corpus-index parallel range length mismatch");
    }
    ids.flush()?;
    Ok(canonical_logical)
}

pub(super) fn scan_pack_inputs_parallel(
    root: &Path,
    records: &[KernelRecord],
    index_path: &Path,
    ids32_raw: &Path,
    workers: usize,
) -> Result<PackScan> {
    let boundaries = declared_boundaries(records)?;
    let instructions = *boundaries.last().expect("terminal boundary");
    let mut ranges = balanced_record_ranges(&boundaries, workers);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .context("build corpus-index scan worker pool")?;
    let target_rows = std::iter::once(0)
        .chain(ranges.iter().map(|range| range.row_end))
        .collect::<Vec<_>>();
    let offsets = index_row_offsets(&pool, index_path, &target_rows, workers)?;
    for (index, range) in ranges.iter_mut().enumerate() {
        range.index_start = offsets[index];
        range.index_end = offsets[index + 1];
    }
    let ids32_bytes = instructions
        .checked_mul(4)
        .context("temporary id size overflow")?;
    let ids = create_new(ids32_raw)?;
    ids.set_len(ids32_bytes)?;
    drop(ids);
    let dictionary = SharedDictionary::new(workers);
    let identities = sass_identities(root, records)?;

    let (scan_result, index_hash, raw_sass_hash) = std::thread::scope(|scope| {
        let index_hash = scope.spawn(|| hash_file(index_path));
        let raw_sass_hash = scope.spawn(|| hash_raw_sass_blocks(root, records));
        let scan_results = pool.install(|| {
            ranges
                .par_iter()
                .map(|range| {
                    scan_pack_range(root, records, index_path, ids32_raw, *range, &dictionary)
                })
                .collect::<Vec<_>>()
        });
        let scan_result = scan_results.into_iter().collect::<Result<Vec<_>>>();
        let index_hash = index_hash
            .join()
            .map_err(|_| anyhow::anyhow!("corpus-index hash worker panicked"))?;
        let raw_sass_hash = raw_sass_hash
            .join()
            .map_err(|_| anyhow::anyhow!("corpus-index SASS hash worker panicked"))?;
        Ok::<_, anyhow::Error>((scan_result, index_hash, raw_sass_hash))
    })?;
    let canonical_logical = scan_result?.into_iter().all(|canonical| canonical);
    File::open(ids32_raw)?.sync_all()?;

    Ok(PackScan {
        entries: dictionary.into_entries()?,
        boundaries,
        instructions,
        index_sha256: index_hash?,
        logical_sass_sha256: if canonical_logical {
            raw_sass_hash?
        } else {
            hash_logical_sass_blocks(root, records)?
        },
        sass_identities: identities,
    })
}
