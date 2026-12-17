// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

use cuda_parsers::{cubin::Cubin, elf::Elf, fatbin};
fn main() {
    for path in std::env::args().skip(1) {
        let data = std::fs::read(&path).unwrap();
        println!(
            "== {} (fatbin={}) size={}",
            path,
            fatbin::is_fatbin(&data),
            data.len()
        );
        match fatbin::parse(&data) {
            Ok(entries) => {
                for (i, e) in entries.iter().enumerate() {
                    let kindname = if e.is_elf() {
                        "ELF"
                    } else if e.is_ptx() {
                        "PTX"
                    } else {
                        "?"
                    };
                    let parsed = if e.is_elf() {
                        match Elf::parse(&e.payload) {
                            Ok(elf) => format!(
                                "elf sm={} sections={} kernels={}",
                                elf.header.sm_arch(),
                                elf.sections.len(),
                                Cubin { elf }.kernels().len()
                            ),
                            Err(er) => format!("ELF PARSE ERR {er}"),
                        }
                    } else {
                        format!("{} bytes", e.payload.len())
                    };
                    println!(
                        "  [{i}] kind={kindname} sm={} comp={} flags={:#x} payload={} -> {}",
                        e.sm_version,
                        e.is_compressed(),
                        e.flags,
                        e.payload.len(),
                        parsed
                    );
                }
            }
            Err(er) => println!("  PARSE ERR {er}"),
        }
    }
}
