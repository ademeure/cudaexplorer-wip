// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! Dump/edit/apply for cubins, fatbins and registered host ELF containers (TOOLCHAIN.md).
//! Apply starts from fingerprinted original bytes; no edit preserves every container layer.
//! Same-length .bin edits preserve instruction positions; length/reordering edits need provenance .map.
//! The caller/--assembler produces code. Fatbin slots are 8-aligned; host growth appends a new segment.
//! LZ4 edits refuse: no LZ4 compressor is shipped.

mod apply;
mod dump;
mod host_elf;
mod manifest;
mod map_file;

use std::io;

pub use apply::{apply, ApplyOptions, ApplyReport, KernelTableCopy};
pub use dump::{dump, dump_without_disasm};
pub use manifest::{
    detect_kind, fnv1a, kernel_file_stem, load_manifest, Compression, CubinRecord, EditableKernel,
    InputKind, KernelRecord, Manifest, KERNEL_STEM_MAX, KERNEL_STEM_PREFIX,
};

fn io_err(m: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m.into())
}

fn map_elf_err(e: crate::elf::Error) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("elf: {e}"))
}

fn map_fatbin_err(e: crate::fatbin::Error) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("fatbin: {e}"))
}
