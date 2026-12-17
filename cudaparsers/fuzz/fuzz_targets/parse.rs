// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

// Coverage-guided fuzz target for the malformed-input surface. Every entry
// point that consumes bytes from a possibly-wrong/low-quality binary must return
// an error, never panic or hang. Seed the corpus from tests/fixtures, then:
//   cargo +nightly fuzz run parse -- -max_len=65536
#![no_main]

use cuda_parsers::{cubin, dwarf_line, elf, fatbin, nvinfo, toolchain};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = elf::Elf::scan_headers(data);
    let _ = elf::Elf::parse(data);
    let _ = dwarf_line::parse_section(data);
    let _ = nvinfo::iter_raw(data).count();
    let _ = nvinfo::parse_strict(data);
    let _ = nvinfo::try_parse_indirect_branch_targets(data);
    if let Ok(s) = std::str::from_utf8(data) {
        let _ = dwarf_line::LineMap::parse_json(s);
    }
    let _ = fatbin::is_fatbin(data);
    let _ = fatbin::parse(data); // includes LZ4/zstd decode
    if fatbin::is_fatbin(data) {
        let _ = fatbin::fatbin_size(data);
        let _ = fatbin::cubins(data);
        let _ = fatbin::replace_elf_payload(data, 0, b"\x7fELF tiny");
    }
    let _ = toolchain::detect_kind(data);
    if let Ok(cb) = cubin::Cubin::parse(data) {
        let _ = cb.validate();
        let _ = cb.kernels();
        let _ = cb.elf.try_to_bytes();
    }
});
