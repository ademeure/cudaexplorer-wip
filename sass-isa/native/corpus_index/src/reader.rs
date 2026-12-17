//! Reading and verifying a packed index.

use super::*;

pub(super) fn allocate(len: usize, noun: &str) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .with_context(|| format!("cannot allocate {noun}"))?;
    bytes.resize(len, 0);
    Ok(bytes)
}

pub(super) fn decode_section(compressed: &[u8], raw_len: u64, want_hash: &str) -> Result<Vec<u8>> {
    let raw_len = usize::try_from(raw_len).context("raw section too large")?;
    let mut raw = allocate(
        raw_len.checked_add(1).context("raw length overflow")?,
        "section",
    )?;
    raw.clear();
    let mut decoder = zstd::stream::read::Decoder::with_buffer(Cursor::new(compressed))?;
    decoder.window_log_max(DEFAULT_WINDOW_LOG)?;
    let mut decoder = decoder.single_frame();
    decoder
        .by_ref()
        .take(raw_len as u64 + 1)
        .read_to_end(&mut raw)
        .context("invalid zstd section")?;
    if raw.len() != raw_len {
        bail!(
            "section size mismatch: expected {raw_len}, got {}",
            raw.len()
        );
    }
    if decoder.finish().position() != compressed.len() as u64 {
        bail!("zstd section contains trailing bytes or multiple frames");
    }
    if hash_hex(&raw) != want_hash {
        bail!("section SHA-256 mismatch");
    }
    Ok(raw)
}

pub(super) fn validate_manifest(
    manifest: &Manifest,
    version: u32,
    manifest_len: u64,
    physical_len: u64,
) -> Result<()> {
    if manifest.format != FORMAT || manifest.version != version {
        bail!("unsupported corpus-index format/version");
    }
    if !matches!(manifest.id_width, 3 | 4) {
        bail!("invalid id width {}", manifest.id_width);
    }
    if (manifest.dictionary_entries <= 1 << 24) != (manifest.id_width == 3) {
        bail!("non-canonical id width");
    }
    let limits = [
        (
            "dictionary_entries",
            manifest.dictionary_entries as u64,
            MAX_DICTIONARY_ENTRIES as u64,
        ),
        ("kernels", manifest.kernels as u64, MAX_KERNELS as u64),
        ("instructions", manifest.instructions, MAX_INSTRUCTIONS),
        (
            "dictionary_raw_bytes",
            manifest.dictionary_raw_bytes,
            MAX_DICTIONARY_RAW_BYTES,
        ),
        ("ids_raw_bytes", manifest.ids_raw_bytes, MAX_IDS_RAW_BYTES),
        (
            "boundaries_raw_bytes",
            manifest.boundaries_raw_bytes,
            MAX_BOUNDARIES_RAW_BYTES,
        ),
    ];
    for (field, value, limit) in limits {
        ensure_limit(field, value, limit)?;
    }
    if manifest.dictionary_entries as u64 > manifest.dictionary_raw_bytes / 4 {
        bail!("dictionary entry count exceeds raw length");
    }
    let want_ids = manifest
        .instructions
        .checked_mul(manifest.id_width as u64)
        .context("id size overflow")?;
    if manifest.ids_raw_bytes != want_ids {
        bail!("id count/size mismatch");
    }
    let want_boundaries = (manifest.kernels as u64 + 1)
        .checked_mul(8)
        .context("boundary size overflow")?;
    if manifest.boundaries_raw_bytes != want_boundaries {
        bail!("kernel boundary count/size mismatch");
    }
    let expected = [
        12_u64,
        manifest_len,
        manifest.dictionary_compressed_bytes,
        manifest.ids_compressed_bytes,
        manifest.boundaries_compressed_bytes,
    ]
    .into_iter()
    .try_fold(0_u64, u64::checked_add)
    .context("physical size overflow")?;
    if expected != physical_len {
        bail!("corpus-index physical length mismatch");
    }
    Ok(())
}

pub(super) struct IndexSections {
    pub(super) manifest: Manifest,
    pub(super) version: u32,
    pub(super) dictionary: Vec<u8>,
    pub(super) ids: Vec<u8>,
    pub(super) boundaries: Vec<u8>,
}

pub(super) fn read_index_sections(path: &Path, pool: Option<&rayon::ThreadPool>) -> Result<IndexSections> {
    let mut file = File::open(path).with_context(|| format!("read {}", path.display()))?;
    let physical_len = file.metadata()?.len();
    if physical_len > MAX_FILE_BYTES {
        bail!("corpus-index exceeds documented file-size limit");
    }
    let mut header = [0_u8; 12];
    file.read_exact(&mut header)
        .context("truncated corpus-index header")?;
    let version = match &header[..8] {
        magic if magic == MAGIC => VERSION,
        magic if magic == MAGIC_V2 => VERSION_V2,
        _ => bail!("bad corpus-index magic"),
    };
    let manifest_len = u32::from_le_bytes(header[8..].try_into()?) as u64;
    if manifest_len > MAX_MANIFEST_BYTES {
        bail!("manifest exceeds documented size limit");
    }
    let mut manifest_json = allocate(manifest_len as usize, "manifest")?;
    file.read_exact(&mut manifest_json)
        .context("truncated manifest")?;
    let manifest: Manifest = serde_json::from_slice(&manifest_json)?;
    validate_manifest(&manifest, version, manifest_len, physical_len)?;
    let specs = [
        (
            manifest.dictionary_compressed_bytes,
            manifest.dictionary_raw_bytes,
            manifest.dictionary_sha256.as_str(),
        ),
        (
            manifest.ids_compressed_bytes,
            manifest.ids_raw_bytes,
            manifest.ids_sha256.as_str(),
        ),
        (
            manifest.boundaries_compressed_bytes,
            manifest.boundaries_raw_bytes,
            manifest.boundaries_sha256.as_str(),
        ),
    ];
    let mut compressed = Vec::with_capacity(specs.len());
    for (compressed_len, _raw_len, _hash) in specs {
        let len = usize::try_from(compressed_len).context("compressed section too large")?;
        let mut section = allocate(len, "compressed section")?;
        file.read_exact(&mut section)?;
        compressed.push(section);
    }
    let decoded = if let Some(pool) = pool {
        let results = pool.install(|| {
            compressed
                .into_par_iter()
                .zip(specs.into_par_iter())
                .map(|(section, (_compressed_len, raw_len, hash))| {
                    decode_section(&section, raw_len, hash)
                })
                .collect::<Vec<_>>()
        });
        results.into_iter().collect::<Result<Vec<_>>>()?
    } else {
        compressed
            .into_iter()
            .zip(specs)
            .map(|(section, (_compressed_len, raw_len, hash))| {
                decode_section(&section, raw_len, hash)
            })
            .collect::<Result<Vec<_>>>()?
    };
    let [dictionary, ids, boundaries] = decoded
        .try_into()
        .map_err(|_| anyhow::anyhow!("missing corpus-index section"))?;
    Ok(IndexSections {
        manifest,
        version,
        dictionary,
        ids,
        boundaries,
    })
}

pub(super) fn dictionary_ranges(raw: &[u8], manifest: &Manifest, version: u32) -> Result<Vec<(u32, u32)>> {
    let mut dictionary = Vec::with_capacity(manifest.dictionary_entries as usize);
    let mut pos = 0_usize;
    for _ in 0..manifest.dictionary_entries {
        let len_bytes = raw
            .get(pos..pos + 4)
            .context("truncated dictionary length")?;
        let len = u32::from_le_bytes(len_bytes.try_into()?) as usize;
        pos += 4;
        let end = pos.checked_add(len).context("dictionary length overflow")?;
        std::str::from_utf8(raw.get(pos..end).context("truncated dictionary entry")?)?;
        dictionary.push((u32::try_from(pos)?, u32::try_from(end)?));
        pos = end;
    }
    if pos != raw.len() {
        bail!("trailing dictionary bytes");
    }
    let text =
        |range: &(u32, u32)| std::str::from_utf8(&raw[range.0 as usize..range.1 as usize]).unwrap();
    if version == VERSION
        && !dictionary
            .windows(2)
            .all(|pair| text(&pair[0]) < text(&pair[1]))
    {
        bail!("v3 dictionary entries are not in lexical order");
    }
    if version == VERSION_V2 {
        let mut seen = HashSet::with_capacity(dictionary.len());
        if dictionary.iter().any(|range| !seen.insert(text(range))) {
            bail!("duplicate dictionary entry");
        }
    }
    Ok(dictionary)
}

pub(super) fn build_dictionary(raw: &[u8], manifest: &Manifest, version: u32) -> Result<Dictionary> {
    let ranges = dictionary_ranges(raw, manifest, version)?;
    // One `\n` replaces each 4-byte length prefix, so the blob is smaller than
    // the raw section it is built from.
    let mut dictionary = Dictionary::with_capacity(ranges.len(), raw.len());
    for (start, end) in ranges {
        dictionary.push(&raw[start as usize..end as usize]);
    }
    Ok(dictionary)
}

pub(super) fn dictionary_text(raw: &[u8], range: (u32, u32)) -> &str {
    // `dictionary_ranges` validates every range and its UTF-8 before this
    // helper is used. Avoid repeating that validation for all 80M IDs.
    unsafe { std::str::from_utf8_unchecked(&raw[range.0 as usize..range.1 as usize]) }
}

pub(super) fn ids(raw: &[u8], width: u8) -> impl Iterator<Item = u32> + '_ {
    raw.chunks_exact(width as usize).map(move |value| {
        if width == 3 {
            read_u24(value)
        } else {
            u32::from_le_bytes(value.try_into().expect("four-byte chunk"))
        }
    })
}

pub(super) fn validate_ids(raw: &[u8], manifest: &Manifest, version: u32) -> Result<()> {
    let want = manifest
        .instructions
        .checked_mul(manifest.id_width as u64)
        .context("id size overflow")?;
    if raw.len() as u64 != want {
        bail!("id count/size mismatch");
    }
    if version == VERSION {
        let mut used = vec![false; manifest.dictionary_entries as usize];
        for id in ids(raw, manifest.id_width) {
            if id >= manifest.dictionary_entries {
                bail!("dictionary id {id} is out of range");
            }
            used[id as usize] = true;
        }
        if used.iter().any(|value| !value) {
            bail!("dictionary contains unused entries");
        }
    } else {
        if let Some(id) = ids(raw, manifest.id_width).find(|id| *id >= manifest.dictionary_entries)
        {
            bail!("dictionary id {id} is out of range");
        }
        let mut next = 0_u32;
        for id in ids(raw, manifest.id_width) {
            if id > next {
                bail!("dictionary entries are not in first-occurrence order");
            }
            if id == next {
                next += 1;
            }
        }
        if next != manifest.dictionary_entries {
            bail!("dictionary contains unused trailing entries");
        }
    }
    Ok(())
}

pub(super) fn decode_boundaries(raw: &[u8], manifest: &Manifest) -> Result<Vec<u64>> {
    let want = (manifest.kernels as u64 + 1)
        .checked_mul(8)
        .context("boundary size overflow")?;
    if raw.len() as u64 != want {
        bail!("kernel boundary count/size mismatch");
    }
    let boundaries = raw
        .chunks_exact(8)
        .map(|value| u64::from_le_bytes(value.try_into().expect("eight-byte chunk")))
        .collect::<Vec<_>>();
    if boundaries.first() != Some(&0) || boundaries.last() != Some(&manifest.instructions) {
        bail!("kernel boundaries do not span the instruction stream");
    }
    if boundaries.windows(2).any(|pair| pair[0] > pair[1]) {
        bail!("kernel boundaries are not monotonic");
    }
    Ok(boundaries)
}

pub(super) fn reconstructed_index_hash<'a, F>(
    dictionary: &F,
    ids_raw: &[u8],
    boundaries: &[u64],
    manifest: &Manifest,
) -> String
where
    F: Fn(u32) -> &'a str + Sync,
{
    let width = manifest.id_width as usize;
    let mut index_hash = Sha256::new();
    for (kid, pair) in boundaries.windows(2).enumerate() {
        let kid = kid.to_string();
        for row in pair[0]..pair[1] {
            let offset = row as usize * width;
            let id = if width == 3 {
                read_u24(&ids_raw[offset..offset + width])
            } else {
                u32::from_le_bytes(ids_raw[offset..offset + width].try_into().unwrap())
            };
            let text = dictionary(id);
            index_hash.update(kid.as_bytes());
            index_hash.update(b"\t");
            index_hash.update(text.as_bytes());
            index_hash.update(b"\n");
        }
    }
    finish_hash(index_hash)
}

pub(super) fn reconstructed_sass_hash<'a, F>(
    dictionary: &F,
    ids_raw: &[u8],
    boundaries: &[u64],
    manifest: &Manifest,
) -> String
where
    F: Fn(u32) -> &'a str + Sync,
{
    let width = manifest.id_width as usize;
    let mut sass_hash = Sha256::new();
    for pair in boundaries.windows(2) {
        for row in pair[0]..pair[1] {
            let offset = row as usize * width;
            let id = if width == 3 {
                read_u24(&ids_raw[offset..offset + width])
            } else {
                u32::from_le_bytes(ids_raw[offset..offset + width].try_into().unwrap())
            };
            update_logical_sass(&mut sass_hash, (row - pair[0]) * 16, dictionary(id));
        }
    }
    finish_hash(sass_hash)
}

pub(super) fn reconstructed_hashes<'a, F>(
    dictionary: &F,
    ids_raw: &[u8],
    boundaries: &[u64],
    manifest: &Manifest,
) -> (String, String)
where
    F: Fn(u32) -> &'a str + Sync,
{
    let width = manifest.id_width as usize;
    let mut index_hash = Sha256::new();
    let mut sass_hash = Sha256::new();
    for (kid, pair) in boundaries.windows(2).enumerate() {
        let kid = kid.to_string();
        for row in pair[0]..pair[1] {
            let offset = row as usize * width;
            let id = if width == 3 {
                read_u24(&ids_raw[offset..offset + width])
            } else {
                u32::from_le_bytes(ids_raw[offset..offset + width].try_into().unwrap())
            };
            let text = dictionary(id);
            index_hash.update(kid.as_bytes());
            index_hash.update(b"\t");
            index_hash.update(text.as_bytes());
            index_hash.update(b"\n");
            update_logical_sass(&mut sass_hash, (row - pair[0]) * 16, text);
        }
    }
    (finish_hash(index_hash), finish_hash(sass_hash))
}

pub(super) fn validate_reconstruction<'a, F>(
    dictionary: F,
    ids_raw: &[u8],
    boundaries: &[u64],
    manifest: &Manifest,
    pool: Option<&rayon::ThreadPool>,
) -> Result<()>
where
    F: Fn(u32) -> &'a str + Sync,
{
    let (index_hash, sass_hash) = if let Some(pool) = pool {
        pool.install(|| {
            rayon::join(
                || reconstructed_index_hash(&dictionary, ids_raw, boundaries, manifest),
                || reconstructed_sass_hash(&dictionary, ids_raw, boundaries, manifest),
            )
        })
    } else {
        reconstructed_hashes(&dictionary, ids_raw, boundaries, manifest)
    };
    if index_hash != manifest.index_sha256 {
        bail!("logical index reconstruction SHA-256 mismatch");
    }
    if sass_hash != manifest.logical_sass_sha256 {
        bail!("logical SASS reconstruction SHA-256 mismatch");
    }
    Ok(())
}

impl PackedIndex {
    /// Load and fully verify a v2 or v3 index. No unchecked/partial read path exists.
    pub fn open(path: &Path) -> Result<Self> {
        let IndexSections {
            manifest,
            version,
            dictionary: dictionary_raw,
            ids: ids_raw,
            boundaries: boundaries_raw,
        } = read_index_sections(path, None)?;
        let dictionary = build_dictionary(&dictionary_raw, &manifest, version)?;
        // The raw section is no longer needed: release it before the ID vector
        // is materialized so the load peak stays close to the resident size.
        drop(dictionary_raw);
        validate_ids(&ids_raw, &manifest, version)?;
        let boundaries = decode_boundaries(&boundaries_raw, &manifest)?;
        validate_reconstruction(
            |id| dictionary.text(id),
            &ids_raw,
            &boundaries,
            &manifest,
            None,
        )?;
        let ids = ids(&ids_raw, manifest.id_width).collect();
        Ok(Self {
            manifest,
            dictionary,
            ids,
            boundaries,
        })
    }

    /// Fully verify an index without materializing a second `u32` ID vector.
    pub fn verify(path: &Path) -> Result<Manifest> {
        Self::verify_with_workers(path, 1)
    }

    /// Fully verify an index while fanning out independent sections and hashes.
    pub fn verify_with_workers(path: &Path, workers: usize) -> Result<Manifest> {
        if !(1..=MAX_PACK_WORKERS).contains(&workers) {
            bail!("corpus-index workers must be in 1..={MAX_PACK_WORKERS}");
        }
        let pool = (workers > 1)
            .then(|| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(workers)
                    .build()
                    .context("build corpus-index verify pool")
            })
            .transpose()?;
        let IndexSections {
            manifest,
            version,
            dictionary: dictionary_raw,
            ids: ids_raw,
            boundaries: boundaries_raw,
        } = read_index_sections(path, pool.as_ref())?;
        let (dictionary, boundaries) = if let Some(pool) = pool.as_ref() {
            let (dictionary, (valid_ids, boundaries)) = pool.install(|| {
                rayon::join(
                    || dictionary_ranges(&dictionary_raw, &manifest, version),
                    || {
                        rayon::join(
                            || validate_ids(&ids_raw, &manifest, version),
                            || decode_boundaries(&boundaries_raw, &manifest),
                        )
                    },
                )
            });
            let dictionary = dictionary?;
            valid_ids?;
            let boundaries = boundaries?;
            (dictionary, boundaries)
        } else {
            let dictionary = dictionary_ranges(&dictionary_raw, &manifest, version)?;
            validate_ids(&ids_raw, &manifest, version)?;
            let boundaries = decode_boundaries(&boundaries_raw, &manifest)?;
            (dictionary, boundaries)
        };
        validate_reconstruction(
            |id| dictionary_text(&dictionary_raw, dictionary[id as usize]),
            &ids_raw,
            &boundaries,
            &manifest,
            pool.as_ref(),
        )?;
        Ok(manifest)
    }

    pub fn kernel(&self, kid: u32) -> Result<Vec<(u64, &str)>> {
        let pair = self
            .boundaries
            .get(kid as usize..kid as usize + 2)
            .with_context(|| format!("kernel {kid} is out of range"))?;
        Ok(self.ids[pair[0] as usize..pair[1] as usize]
            .iter()
            .enumerate()
            .map(|(row, id)| (row as u64 * 16, self.dictionary.text(*id)))
            .collect())
    }

    /// Instruction IDs of one kernel. `kid` must be a valid kernel id.
    #[inline]
    pub(crate) fn kernel_ids(&self, kid: usize) -> &[u32] {
        let pair = &self.boundaries[kid..kid + 2];
        &self.ids[pair[0] as usize..pair[1] as usize]
    }

    #[inline]
    pub(crate) fn dictionary_text(&self, id: u32) -> &str {
        self.dictionary.text(id)
    }

    /// Every matching kernel with its examples (see `search_all`).
    pub fn search(
        &self,
        query: &str,
        query_b: Option<&str>,
        ignore_case: bool,
        examples: usize,
    ) -> Result<SearchResult> {
        self.search_all(query, query_b, ignore_case, examples)
    }
}
