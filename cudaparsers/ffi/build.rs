// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! Records the crate's build inputs in the library, so that any `cargo build` stamps it: make, the
//! release, the images and the self-host bundle all build it with plain cargo (scripts/native_libs.py).
//!
//! The record is Cargo.toml, Cargo.lock and every .rs file under src/, in sorted order of their path
//! from the crate, each as the path, a NUL, the byte length in decimal, a NUL and the bytes.
//! `cp_source` returns it, and rsi_core.cudaparsers_native compares its sha256 with `source_digest()`,
//! which hashes the same record read from the files on disk.

use std::{env, fs, path::Path};

/// The .rs files under `dir`, as "/"-joined paths from the crate (`rel` is `dir`'s). It refuses what
/// source_digest() refuses: a symlinked folder, which neither side follows, and a .rs path that is not
/// UTF-8. Any other name, UTF-8 or not, is only looked at for its extension.
fn rs_files(dir: &Path, rel: &Path, out: &mut Vec<String>) {
    for entry in fs::read_dir(dir).unwrap_or_else(|e| panic!("cannot list {}: {e}", dir.display())) {
        let entry = entry.unwrap_or_else(|e| panic!("cannot list {}: {e}", dir.display()));
        let name = entry.file_name();
        let path = rel.join(&name);
        if entry.path().is_dir() {
            if entry.file_type().map(|t| t.is_symlink()).unwrap_or(false) {
                panic!("{} is a symlinked folder, which the identity does not follow", path.display());
            }
            rs_files(&entry.path(), &path, out);
        } else if name.to_string_lossy().ends_with(".rs") {
            let parts: Vec<&str> = path
                .iter()
                .map(|part| part.to_str().unwrap_or_else(|| panic!("{} is not a UTF-8 path", path.display())))
                .collect();
            out.push(parts.join("/"));
        }
    }
}

fn main() {
    let crate_dir = env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR");
    let root = Path::new(&crate_dir);
    let mut names = vec!["Cargo.toml".to_string(), "Cargo.lock".to_string()];
    rs_files(&root.join("src"), Path::new("src"), &mut names);
    names.sort();
    let mut record = Vec::new();
    for rel in &names {
        let data = fs::read(root.join(rel)).unwrap_or_else(|e| panic!("cannot read {rel}: {e}"));
        record.extend_from_slice(format!("{rel}\0{}\0", data.len()).as_bytes());
        record.extend_from_slice(&data);
    }
    let out = Path::new(&env::var("OUT_DIR").expect("cargo sets OUT_DIR")).join("build_inputs");
    fs::write(&out, record).unwrap_or_else(|e| panic!("cannot write {}: {e}", out.display()));
    for input in ["Cargo.toml", "Cargo.lock", "src"] {
        println!("cargo:rerun-if-changed={input}");
    }
}
