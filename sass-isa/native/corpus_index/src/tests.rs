use super::*;
use std::io::Write;
use tempfile::tempdir;

fn fixture() -> tempfile::TempDir {
    let dir = tempdir().unwrap();
    fs::create_dir(dir.path().join("sass")).unwrap();
    fs::write(
        dir.path().join("kernels.jsonl"),
        concat!(
            "{\"id\":0,\"n_sass\":3,\"shard\":0,\"s_off\":0,\"s_len\":35}\n",
            "{\"id\":1,\"n_sass\":2,\"shard\":0,\"s_off\":35,\"s_len\":19}\n"
        ),
    )
    .unwrap();
    fs::write(
        dir.path().join("sass/00.txt"),
        "0000\tMOV R0, R1\n0010\tNOP\n0020\tEXIT\n0000\tNOP\n0010\tEXIT\n",
    )
    .unwrap();
    fs::write(
        dir.path().join("index.tsv"),
        "0\tMOV R0, R1\n0\tNOP\n0\tEXIT\n1\tNOP\n1\tEXIT\n",
    )
    .unwrap();
    dir
}

fn add_aux_fixture(dir: &Path) {
    for kind in ["ptx", "linemap", "src", "srcmap"] {
        fs::create_dir(dir.join(kind)).unwrap();
    }
    fs::write(dir.join("ptx/00.txt"), "ptx\n\0\0\n").unwrap();
    fs::write(dir.join("linemap/00.json"), r#"{"0":{"0":7}}"#).unwrap();
    fs::write(dir.join("src/00.txt"), "{\"a.cu\":{\"7\":\"x\"}}\n\0\0\n").unwrap();
    fs::write(dir.join("srcmap/00.json"), r#"{"0":{"0":["a.cu",7]}}"#).unwrap();
}

fn dictionary_bytes(entries: &[&str]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for entry in entries {
        bytes.extend_from_slice(&(entry.len() as u32).to_le_bytes());
        bytes.extend_from_slice(entry.as_bytes());
    }
    bytes
}

fn legacy_fixture_sections(dictionary: &mut Vec<u8>, ids: &mut Vec<u8>) {
    *dictionary = dictionary_bytes(&["MOV R0, R1", "NOP", "EXIT"]);
    *ids = [0_u32, 1, 2, 1, 2]
        .into_iter()
        .flat_map(|id| id.to_le_bytes()[..3].to_vec())
        .collect();
}

fn manifest_magic(version: u32) -> &'static [u8; 8] {
    if version == VERSION_V2 {
        MAGIC_V2
    } else {
        MAGIC
    }
}

fn mutate(
    path: &Path,
    change: impl FnOnce(&mut Manifest, &mut Vec<u8>, &mut Vec<u8>, &mut Vec<u8>),
) {
    let bytes = fs::read(path).unwrap();
    let manifest_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let mut manifest: Manifest = serde_json::from_slice(&bytes[12..12 + manifest_len]).unwrap();
    let mut cursor = 12 + manifest_len;
    let mut section = |len| {
        let end = cursor + len as usize;
        let raw = zstd::stream::decode_all(&bytes[cursor..end]).unwrap();
        cursor = end;
        raw
    };
    let mut dictionary = section(manifest.dictionary_compressed_bytes);
    let mut ids = section(manifest.ids_compressed_bytes);
    let mut boundaries = section(manifest.boundaries_compressed_bytes);
    change(&mut manifest, &mut dictionary, &mut ids, &mut boundaries);
    let compressed = [&dictionary, &ids, &boundaries]
        .map(|raw| zstd::stream::encode_all(raw.as_slice(), 1).unwrap());
    manifest.dictionary_raw_bytes = dictionary.len() as u64;
    manifest.ids_raw_bytes = ids.len() as u64;
    manifest.boundaries_raw_bytes = boundaries.len() as u64;
    manifest.dictionary_compressed_bytes = compressed[0].len() as u64;
    manifest.ids_compressed_bytes = compressed[1].len() as u64;
    manifest.boundaries_compressed_bytes = compressed[2].len() as u64;
    manifest.dictionary_sha256 = hash_hex(&dictionary);
    manifest.ids_sha256 = hash_hex(&ids);
    manifest.boundaries_sha256 = hash_hex(&boundaries);
    let json = serde_json::to_vec(&manifest).unwrap();
    let mut out = File::create(path).unwrap();
    out.write_all(manifest_magic(manifest.version)).unwrap();
    out.write_all(&(json.len() as u32).to_le_bytes()).unwrap();
    out.write_all(&json).unwrap();
    for section in compressed {
        out.write_all(&section).unwrap();
    }
}

fn rewrite_compressed(path: &Path, change: impl FnOnce(&mut Manifest, &mut [Vec<u8>; 3])) {
    let bytes = fs::read(path).unwrap();
    let manifest_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let mut manifest: Manifest = serde_json::from_slice(&bytes[12..12 + manifest_len]).unwrap();
    let mut cursor = 12 + manifest_len;
    let mut take = |len: u64| {
        let end = cursor + len as usize;
        let section = bytes[cursor..end].to_vec();
        cursor = end;
        section
    };
    let mut sections = [
        take(manifest.dictionary_compressed_bytes),
        take(manifest.ids_compressed_bytes),
        take(manifest.boundaries_compressed_bytes),
    ];
    change(&mut manifest, &mut sections);
    manifest.dictionary_compressed_bytes = sections[0].len() as u64;
    manifest.ids_compressed_bytes = sections[1].len() as u64;
    manifest.boundaries_compressed_bytes = sections[2].len() as u64;
    let json = serde_json::to_vec(&manifest).unwrap();
    let mut out = File::create(path).unwrap();
    out.write_all(manifest_magic(manifest.version)).unwrap();
    out.write_all(&(json.len() as u32).to_le_bytes()).unwrap();
    out.write_all(&json).unwrap();
    for section in sections {
        out.write_all(&section).unwrap();
    }
}

#[test]
fn logical_sass_addresses_keep_canonical_hex_format() {
    let mut hash = Sha256::new();
    update_logical_sass(&mut hash, 0, "NOP");
    update_logical_sass(&mut hash, 0x1234, "EXIT");
    update_logical_sass(&mut hash, 0x12345, "BRA 0x0");
    assert_eq!(
        finish_hash(hash),
        hash_hex(b"0000\tNOP\n1234\tEXIT\n12345\tBRA 0x0\n")
    );
}

#[test]
fn auxiliary_cache_touch_controls_shared_lru_eviction() {
    let key = |kind: &str, shard| (kind.to_owned(), shard);
    let (a, b, c, d) = (
        key("ptx", 0),
        key("linemap", 0),
        key("src", 0),
        key("srcmap", 0),
    );
    let mut cache = AuxCache::new(3);
    cache.insert(a.clone(), AuxCacheValue::Bytes(Vec::new()), 1);
    cache.insert(b.clone(), AuxCacheValue::Map(serde_json::Map::new()), 1);
    cache.insert(c.clone(), AuxCacheValue::Bytes(Vec::new()), 1);

    assert!(cache.touch(&a));
    cache.insert(d.clone(), AuxCacheValue::Map(serde_json::Map::new()), 1);
    assert!(cache.get(&b).is_none());
    assert!(cache.get(&a).is_some() && cache.get(&c).is_some() && cache.get(&d).is_some());
    assert_eq!(cache.weight, 3);
}

#[test]
fn auxiliary_cache_keeps_one_oversized_entry() {
    let mut cache = AuxCache::new(2);
    cache.insert(("ptx".to_owned(), 0), AuxCacheValue::Bytes(Vec::new()), 1);
    cache.insert(("src".to_owned(), 0), AuxCacheValue::Bytes(Vec::new()), 1);
    let oversized = ("linemap".to_owned(), 0);
    cache.insert(
        oversized.clone(),
        AuxCacheValue::Map(serde_json::Map::new()),
        3,
    );
    assert_eq!(cache.entries.len(), 1);
    assert_eq!(cache.weight, 3);
    assert!(cache.get(&oversized).is_some());

    let small = ("srcmap".to_owned(), 0);
    cache.insert(small.clone(), AuxCacheValue::Map(serde_json::Map::new()), 1);
    assert_eq!(cache.entries.len(), 1);
    assert!(cache.get(&oversized).is_none() && cache.get(&small).is_some());
}

#[test]
fn roundtrip_and_search() {
    let dir = fixture();
    let path = pack(dir.path(), None, 1).unwrap();
    let index = PackedIndex::open(&path).unwrap();
    let verified = PackedIndex::verify(&path).unwrap();
    assert_eq!(verified.index_sha256, index.manifest.index_sha256);
    assert_eq!(index.manifest.dictionary_entries, 3);
    assert_eq!(index.manifest.id_width, 3);
    let texts: Vec<&str> = (0..index.dictionary.len())
        .map(|entry| index.dictionary.text(entry as u32))
        .collect();
    assert!(texts.windows(2).all(|pair| pair[0] < pair[1]));
    assert_eq!(index.kernel(1).unwrap(), vec![(0, "NOP"), (16, "EXIT")]);
    let result = index.search("nop|exit", None, true, 1).unwrap();
    assert_eq!(result.matches.len(), 2);
    assert_eq!(result.matches[0].count, 2);
    let prox = index.search("NOP", Some("EXIT"), false, 3).unwrap();
    assert_eq!(prox.matches.len(), 2);
    assert_eq!(prox.matches[0].pairs[0].0, 16);
    assert!(index
        .search("NOP", None, false, MAX_EXAMPLES + 1)
        .unwrap_err()
        .to_string()
        .contains("examples"));
}

#[test]
fn reader_accepts_strict_v2_and_rejects_cross_version_ordering() {
    let dir = fixture();
    let path = pack(dir.path(), None, 1).unwrap();
    mutate(&path, |manifest, dictionary, ids, _| {
        manifest.version = VERSION_V2;
        legacy_fixture_sections(dictionary, ids);
    });
    assert_eq!(
        PackedIndex::open(&path).unwrap().kernel(1).unwrap(),
        vec![(0, "NOP"), (16, "EXIT")]
    );

    let path = pack(dir.path(), None, 1).unwrap();
    mutate(&path, |manifest, dictionary, _, _| {
        manifest.version = VERSION_V2;
        *dictionary = dictionary_bytes(&["EXIT", "MOV R0, R1", "MOV R0, R1"]);
    });
    assert!(PackedIndex::open(&path)
        .unwrap_err()
        .to_string()
        .contains("duplicate"));

    let path = pack(dir.path(), None, 1).unwrap();
    mutate(&path, |_, dictionary, ids, _| {
        legacy_fixture_sections(dictionary, ids);
    });
    assert!(PackedIndex::open(&path)
        .unwrap_err()
        .to_string()
        .contains("lexical"));
}

#[test]
fn four_byte_ids_write_remapped_values() {
    let input = [1_u32, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
    let mut output = Vec::new();
    remap_ids(input.as_slice(), &mut output, 2, 4, &[7, 3]).unwrap();
    assert_eq!(
        output,
        [3_u32, 7]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>()
    );
}

#[test]
fn parallel_id_remap_preserves_exact_bytes_for_both_widths() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("ids32.raw");
    let values = [3_u32, 0, 2, 1, 3, 2, 0, 1];
    fs::write(
        &input,
        values
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let remap = [7_u32, 3, 5, 1];
    for width in [3_u8, 4] {
        let serial = values
            .into_iter()
            .flat_map(|id| {
                let bytes = remap[id as usize].to_le_bytes();
                bytes[..width as usize].to_vec()
            })
            .collect::<Vec<_>>();
        let output = dir.path().join(format!("ids{width}.raw"));
        remap_ids_parallel(&input, &output, values.len() as u64, width, &remap, 4).unwrap();
        assert_eq!(fs::read(output).unwrap(), serial);
    }
}

#[test]
fn auxiliary_logical_size_is_rejected_before_io() {
    assert_eq!(
        checked_aux_logical_bytes([MAX_AUX_ENTRY_RAW_BYTES; 32]).unwrap(),
        MAX_AUX_TOTAL_RAW_BYTES
    );
    assert!(checked_aux_logical_bytes([MAX_AUX_ENTRY_RAW_BYTES; 33])
        .unwrap_err()
        .to_string()
        .contains("format limit"));
}

#[test]
fn auxiliary_roundtrip_preserves_slices_maps_and_file_hashes() {
    let dir = fixture();
    add_aux_fixture(dir.path());
    let path = pack_aux(dir.path(), None, 1).unwrap();
    let mut aux = PackedAux::open(&path).unwrap();
    assert_eq!(aux.text("ptx", 0, 0, 4).unwrap(), "ptx\n");
    assert_eq!(aux.map("linemap", 0, 0).unwrap().unwrap()["0"], 7);
    assert_eq!(aux.map("srcmap", 0, 0).unwrap().unwrap()["0"][0], "a.cu");
    assert_eq!(
        aux.manifest.logical_sha256,
        aux_logical_sha(&aux.manifest.entries)
    );
    for entry in &aux.manifest.entries {
        let extension = if matches!(entry.kind.as_str(), "ptx" | "src") {
            "txt"
        } else {
            "json"
        };
        let raw = fs::read(
            dir.path()
                .join(&entry.kind)
                .join(format!("{:02}.{extension}", entry.shard)),
        )
        .unwrap();
        assert_eq!(entry.sha256, hash_hex(&raw));
    }
}

#[test]
fn default_long_window_outputs_are_deterministic_and_golden() {
    let dir = fixture();
    let first = fs::read(pack(dir.path(), None, 19).unwrap()).unwrap();
    let second_path = dir.path().join("second.v3");
    pack(dir.path(), Some(&second_path), 19).unwrap();
    assert_eq!(first, fs::read(second_path).unwrap());

    let parallel_path = dir.path().join("parallel.v3");
    pack_with_window_and_workers(
        dir.path(),
        Some(&parallel_path),
        19,
        DEFAULT_WINDOW_LOG,
        4,
        1,
    )
    .unwrap();
    assert_eq!(first, fs::read(parallel_path).unwrap());

    let mt_first_path = dir.path().join("mt-first.v3");
    let mt_second_path = dir.path().join("mt-second.v3");
    for path in [&mt_first_path, &mt_second_path] {
        pack_with_window_and_workers(dir.path(), Some(path), 19, DEFAULT_WINDOW_LOG, 4, 4)
            .unwrap();
        PackedIndex::verify_with_workers(path, 4).unwrap();
    }
    assert_eq!(
        fs::read(mt_first_path).unwrap(),
        fs::read(mt_second_path).unwrap()
    );

    add_aux_fixture(dir.path());
    assert!(
        pack_aux_with_window_and_workers(dir.path(), None, 19, DEFAULT_WINDOW_LOG, 0,).is_err()
    );
    assert!(pack_aux_with_window_and_workers(
        dir.path(),
        None,
        19,
        DEFAULT_WINDOW_LOG,
        MAX_AUX_WORKERS + 1,
    )
    .is_err());
    let first_aux = fs::read(pack_aux(dir.path(), None, 19).unwrap()).unwrap();
    let second_aux_path = dir.path().join("second.aux");
    pack_aux_with_window_and_workers(
        dir.path(),
        Some(&second_aux_path),
        19,
        DEFAULT_WINDOW_LOG,
        4,
    )
    .unwrap();
    assert_eq!(first_aux, fs::read(&second_aux_path).unwrap());
    PackedAux::open_with_workers(&second_aux_path, 4).unwrap();

    assert_eq!(
        hash_hex(&first),
        "ba80a24c81f0938d63d53df94cf8e13d3e4c50fc750cb2125173d9c18d8bf350"
    );
    assert_eq!(
        hash_hex(&first_aux),
        "d9c2b15470c14344f89b9a921934bba94d47202e1d4975f411cc4240065cbf21"
    );
}

#[test]
fn parallel_pack_preserves_hashes_for_valid_noncanonical_address_spelling() {
    let dir = fixture();
    fs::write(
        dir.path().join("sass/00.txt"),
        "0\tMOV R0, R1\n0010\tNOP\n0020\tEXIT\n0\tNOP\n0010\tEXIT\n",
    )
    .unwrap();
    fs::write(
        dir.path().join("kernels.jsonl"),
        concat!(
            "{\"id\":0,\"n_sass\":3,\"shard\":0,\"s_off\":0,\"s_len\":32}\n",
            "{\"id\":1,\"n_sass\":2,\"shard\":0,\"s_off\":32,\"s_len\":16}\n"
        ),
    )
    .unwrap();
    let serial = dir.path().join("serial.v3");
    let parallel = dir.path().join("parallel.v3");
    pack_with_window_and_workers(dir.path(), Some(&serial), 1, DEFAULT_WINDOW_LOG, 1, 1)
        .unwrap();
    pack_with_window_and_workers(dir.path(), Some(&parallel), 1, DEFAULT_WINDOW_LOG, 8, 1)
        .unwrap();
    assert_eq!(fs::read(serial).unwrap(), fs::read(parallel).unwrap());
}

#[test]
fn parallel_pack_preserves_logical_hash_when_sass_uses_crlf() {
    let dir = fixture();
    let sass_path = dir.path().join("sass/00.txt");
    let crlf = fs::read_to_string(&sass_path)
        .unwrap()
        .replace('\n', "\r\n");
    fs::write(sass_path, crlf).unwrap();
    fs::write(
        dir.path().join("kernels.jsonl"),
        concat!(
            "{\"id\":0,\"n_sass\":3,\"shard\":0,\"s_off\":0,\"s_len\":38}\n",
            "{\"id\":1,\"n_sass\":2,\"shard\":0,\"s_off\":38,\"s_len\":21}\n"
        ),
    )
    .unwrap();
    let serial = dir.path().join("serial.v3");
    let parallel = dir.path().join("parallel.v3");
    pack_with_window_and_workers(dir.path(), Some(&serial), 1, DEFAULT_WINDOW_LOG, 1, 1)
        .unwrap();
    pack_with_window_and_workers(dir.path(), Some(&parallel), 1, DEFAULT_WINDOW_LOG, 4, 1)
        .unwrap();
    assert_eq!(fs::read(serial).unwrap(), fs::read(parallel).unwrap());
}

#[test]
fn parallel_pack_rejects_index_tail_without_publication() {
    let dir = fixture();
    OpenOptions::new()
        .append(true)
        .open(dir.path().join("index.tsv"))
        .unwrap()
        .write_all(b"tail")
        .unwrap();
    let output = dir.path().join("parallel.v3");
    assert!(pack_with_window_and_workers(
        dir.path(),
        Some(&output),
        1,
        DEFAULT_WINDOW_LOG,
        4,
        1,
    )
    .unwrap_err()
    .to_string()
    .contains("final newline"));
    assert!(!output.exists());
}

#[test]
fn parallel_pack_matches_serial_across_many_balanced_ranges() {
    let dir = tempdir().unwrap();
    fs::create_dir(dir.path().join("sass")).unwrap();
    let mut kernels = String::new();
    let mut index = String::new();
    let mut shards = vec![String::new(); 7];
    for id in 0..257_u32 {
        let shard = id as usize % shards.len();
        let rows = (id as usize * 17) % 23;
        let offset = shards[shard].len();
        let mut block = String::new();
        for row in 0..rows {
            let text = format!(
                "OP{} R{}, 0x{:x}",
                row % 11,
                id % 32,
                (id + row as u32) % 97
            );
            block.push_str(&format!("{:04x}\t{text}\n", row * 16));
            index.push_str(&format!("{id}\t{text}\n"));
        }
        kernels.push_str(&format!(
            "{{\"id\":{id},\"n_sass\":{rows},\"shard\":{shard},\"s_off\":{offset},\"s_len\":{}}}\n",
            block.len()
        ));
        shards[shard].push_str(&block);
    }
    fs::write(dir.path().join("kernels.jsonl"), kernels).unwrap();
    fs::write(dir.path().join("index.tsv"), index).unwrap();
    for (shard, text) in shards.into_iter().enumerate() {
        fs::write(
            dir.path().join("sass").join(format!("{shard:02}.txt")),
            text,
        )
        .unwrap();
    }
    let serial = dir.path().join("serial.v3");
    let parallel = dir.path().join("parallel.v3");
    pack_with_window_and_workers(dir.path(), Some(&serial), 1, DEFAULT_WINDOW_LOG, 1, 1)
        .unwrap();
    pack_with_window_and_workers(dir.path(), Some(&parallel), 1, DEFAULT_WINDOW_LOG, 16, 1)
        .unwrap();
    assert_eq!(fs::read(serial).unwrap(), fs::read(parallel).unwrap());
}

#[test]
fn auxiliary_reader_stays_on_its_verified_inode_after_atomic_replacement() {
    let dir = fixture();
    add_aux_fixture(dir.path());
    let path = pack_aux(dir.path(), None, 1).unwrap();
    let mut original = PackedAux::open(&path).unwrap();

    fs::write(dir.path().join("ptx/00.txt"), "new\n\0\0\n").unwrap();
    pack_aux(dir.path(), None, 1).unwrap();
    assert_eq!(original.text("ptx", 0, 0, 4).unwrap(), "ptx\n");
    assert_eq!(
        PackedAux::open(&path)
            .unwrap()
            .text("ptx", 0, 0, 4)
            .unwrap(),
        "new\n"
    );
}

#[test]
fn auxiliary_pack_rejects_input_aliases_and_input_directories() {
    let dir = fixture();
    add_aux_fixture(dir.path());
    let kernels = dir.path().join("kernels.jsonl");
    let ptx = dir.path().join("ptx/00.txt");
    let kernels_before = fs::read(&kernels).unwrap();
    let ptx_before = fs::read(&ptx).unwrap();

    for output in [
        kernels.clone(),
        dir.path().join("ptx/../kernels.jsonl"),
        dir.path().join("ptx/not-an-input.aux"),
    ] {
        assert!(pack_aux(dir.path(), Some(&output), 1).is_err());
    }
    let hardlink = dir.path().join("hardlink.aux");
    fs::hard_link(&ptx, &hardlink).unwrap();
    assert!(pack_aux(dir.path(), Some(&hardlink), 1).is_err());
    assert_eq!(fs::read(kernels).unwrap(), kernels_before);
    assert_eq!(fs::read(ptx).unwrap(), ptx_before);
}

#[test]
fn auxiliary_rejects_corruption_missing_checksums_and_hostile_headers() {
    let dir = fixture();
    add_aux_fixture(dir.path());
    let path = pack_aux(dir.path(), None, 1).unwrap();
    let original = fs::read(&path).unwrap();

    let mut corrupt = original.clone();
    *corrupt.last_mut().unwrap() ^= 1;
    fs::write(&path, corrupt).unwrap();
    assert!(PackedAux::open(&path).is_err());

    let mut unchecked = original;
    let manifest_len = u32::from_le_bytes(unchecked[8..12].try_into().unwrap()) as usize;
    unchecked[12 + manifest_len + 4] &= !0x04;
    fs::write(&path, unchecked).unwrap();
    assert!(PackedAux::open(&path)
        .unwrap_err()
        .to_string()
        .contains("checksummed"));

    let hostile = dir.path().join("hostile.aux");
    let mut header = AUX_MAGIC.to_vec();
    header.extend_from_slice(&(MAX_AUX_MANIFEST_BYTES as u32 + 1).to_le_bytes());
    fs::write(&hostile, header).unwrap();
    assert!(PackedAux::open(&hostile)
        .unwrap_err()
        .to_string()
        .contains("manifest"));
    File::create(&hostile)
        .unwrap()
        .set_len(MAX_AUX_FILE_BYTES + 1)
        .unwrap();
    assert!(PackedAux::open(&hostile)
        .unwrap_err()
        .to_string()
        .contains("file-size"));
}

#[test]
fn pack_rejects_noncanonical_addresses() {
    let dir = fixture();
    let path = dir.path().join("sass/00.txt");
    let text = fs::read_to_string(&path)
        .unwrap()
        .replacen("0010\tNOP", "0018\tNOP", 1);
    fs::write(path, text).unwrap();
    assert!(pack(dir.path(), None, 1)
        .unwrap_err()
        .to_string()
        .contains("cannot omit addresses losslessly"));
    assert!(!dir.path().join(DEFAULT_NAME).exists());
}

#[test]
fn rejects_trailing_and_corrupt_data() {
    let dir = fixture();
    let path = pack(dir.path(), None, 1).unwrap();
    OpenOptions::new()
        .append(true)
        .open(&path)
        .unwrap()
        .write_all(b"x")
        .unwrap();
    assert!(PackedIndex::open(&path)
        .unwrap_err()
        .to_string()
        .contains("physical length"));

    let path = pack(dir.path(), None, 1).unwrap();
    let mut bytes = fs::read(&path).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&path, bytes).unwrap();
    assert!(PackedIndex::open(&path).is_err());
}

#[test]
fn rejects_oversize_bombs_and_multiple_frames_before_large_allocations() {
    let dir = fixture();
    let path = dir.path().join("hostile.v3");
    let mut header = MAGIC.to_vec();
    header.extend_from_slice(&(MAX_MANIFEST_BYTES as u32 + 1).to_le_bytes());
    fs::write(&path, header).unwrap();
    assert!(PackedIndex::open(&path)
        .unwrap_err()
        .to_string()
        .contains("manifest"));

    File::create(&path)
        .unwrap()
        .set_len(MAX_FILE_BYTES + 1)
        .unwrap();
    assert!(PackedIndex::open(&path)
        .unwrap_err()
        .to_string()
        .contains("file-size"));

    let path = pack(dir.path(), None, 1).unwrap();
    rewrite_compressed(&path, |manifest, _| {
        manifest.dictionary_entries = (manifest.dictionary_raw_bytes / 4 + 1) as u32;
    });
    assert!(PackedIndex::open(&path)
        .unwrap_err()
        .to_string()
        .contains("entry count"));

    let path = pack(dir.path(), None, 1).unwrap();
    rewrite_compressed(&path, |_, sections| {
        sections[0].extend(zstd::stream::encode_all(&[][..], 1).unwrap());
    });
    assert!(PackedIndex::open(&path)
        .unwrap_err()
        .to_string()
        .contains("multiple frames"));

    let path = pack(dir.path(), None, 1).unwrap();
    rewrite_compressed(&path, |manifest, sections| {
        let bomb = vec![0; manifest.dictionary_raw_bytes as usize + 1];
        sections[0] = zstd::stream::encode_all(&bomb[..], 1).unwrap();
    });
    assert!(PackedIndex::open(&path)
        .unwrap_err()
        .to_string()
        .contains("size mismatch"));

    let path = pack(dir.path(), None, 1).unwrap();
    rewrite_compressed(&path, |manifest, _| {
        manifest.instructions = MAX_INSTRUCTIONS + 1;
    });
    assert_eq!(
        PackedIndex::open(&path).unwrap_err().to_string(),
        format!(
            "corpus-index instructions={} exceeds format limit {}",
            MAX_INSTRUCTIONS + 1,
            MAX_INSTRUCTIONS
        )
    );

    let path = pack(dir.path(), None, 1).unwrap();
    rewrite_compressed(&path, |manifest, _| {
        manifest.dictionary_entries = MAX_DICTIONARY_ENTRIES + 1;
        manifest.id_width = 4;
    });
    assert_eq!(
        PackedIndex::open(&path).unwrap_err().to_string(),
        format!(
            "corpus-index dictionary_entries={} exceeds format limit {}",
            MAX_DICTIONARY_ENTRIES + 1,
            MAX_DICTIONARY_ENTRIES
        )
    );

    let path = pack(dir.path(), None, 1).unwrap();
    rewrite_compressed(&path, |manifest, _| {
        manifest.dictionary_raw_bytes = MAX_DICTIONARY_RAW_BYTES + 1;
    });
    assert_eq!(
        PackedIndex::open(&path).unwrap_err().to_string(),
        format!(
            "corpus-index dictionary_raw_bytes={} exceeds format limit {}",
            MAX_DICTIONARY_RAW_BYTES + 1,
            MAX_DICTIONARY_RAW_BYTES
        )
    );

    let mut encoder = zstd::stream::write::Encoder::new(Vec::new(), 1).unwrap();
    encoder.window_log(DEFAULT_WINDOW_LOG + 1).unwrap();
    encoder.long_distance_matching(true).unwrap();
    encoder.include_checksum(true).unwrap();
    encoder.write_all(b"x").unwrap();
    let oversized_window = encoder.finish().unwrap();
    let error = decode_section(&oversized_window, 1, &hash_hex(b"x")).unwrap_err();
    assert!(format!("{error:#}").contains("too much memory"));
}

#[test]
fn rejects_deep_structural_corruption_even_with_updated_section_hashes() {
    let dir = fixture();
    let path = pack(dir.path(), None, 1).unwrap();
    mutate(&path, |manifest, _, ids, _| {
        ids[..3].copy_from_slice(&manifest.dictionary_entries.to_le_bytes()[..3]);
    });
    assert!(PackedIndex::open(&path)
        .unwrap_err()
        .to_string()
        .contains("out of range"));

    let path = pack(dir.path(), None, 1).unwrap();
    mutate(&path, |manifest, dictionary, ids, _| {
        manifest.version = VERSION_V2;
        legacy_fixture_sections(dictionary, ids);
        ids[..3].copy_from_slice(&[1, 0, 0]);
    });
    assert!(PackedIndex::open(&path)
        .unwrap_err()
        .to_string()
        .contains("first-occurrence"));

    let path = pack(dir.path(), None, 1).unwrap();
    mutate(&path, |_, _, ids, _| ids[..3].copy_from_slice(&[0, 0, 0]));
    assert!(PackedIndex::open(&path)
        .unwrap_err()
        .to_string()
        .contains("unused entries"));

    let path = pack(dir.path(), None, 1).unwrap();
    mutate(&path, |_, _, _, boundaries| {
        boundaries[8..16].copy_from_slice(&99_u64.to_le_bytes());
    });
    assert!(PackedIndex::open(&path).is_err());

    let path = pack(dir.path(), None, 1).unwrap();
    mutate(&path, |manifest, _, _, _| {
        manifest.index_sha256 = "00".repeat(32)
    });
    assert!(PackedIndex::open(&path)
        .unwrap_err()
        .to_string()
        .contains("reconstruction"));

    let path = pack(dir.path(), None, 1).unwrap();
    mutate(&path, |manifest, _, _, _| manifest.instructions += 1);
    assert!(PackedIndex::open(&path).is_err());
}
