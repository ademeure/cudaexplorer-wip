// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

// Print a summary of a cubin: architecture, kernels, parameters, register and
// stack usage, and each kernel's tracked instruction-offset metadata.
//
//     cargo run --example inspect -- path/to/file.cubin

use cuda_parsers::cubin::Cubin;
use cuda_parsers::nvinfo::{self, OffsetLayout};

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: inspect <file.cubin>");
    let data = std::fs::read(&path).unwrap();
    let cb = Cubin::parse(&data).expect("parse cubin");

    println!("cubin: {path}");
    println!(
        "  arch: sm_{}   sections: {}   segments: {}",
        cb.sm_arch(),
        cb.elf.sections.len(),
        cb.elf.segments.len()
    );

    for k in cb.kernels() {
        println!("\nkernel `{}`", k.name);
        println!(
            "  code: {} bytes ({} instrs)   regs: {}   frame: {}",
            k.size,
            k.size / 16,
            k.regcount.map(|r| r.to_string()).unwrap_or("?".into()),
            k.frame_size.map(|f| f.to_string()).unwrap_or("?".into()),
        );
        if !k.params.is_empty() {
            println!("  params:");
            for p in &k.params {
                println!(
                    "    #{} offset {:#x} size {:#x} (cbank {:#x})",
                    p.ordinal, p.offset, p.size_bytes, p.cbank
                );
            }
        }
        if let Some(isec) = k.info_section {
            for e in cb.nvinfo_entries(isec) {
                if matches!(nvinfo::offset_layout(e.attr), OffsetLayout::None) {
                    continue;
                }
                let offs: Vec<String> = match nvinfo::offset_layout(e.attr) {
                    OffsetLayout::Strided { stride, word } => e
                        .u32_list()
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| i % stride == word)
                        .map(|(_, v)| format!("{v:#x}"))
                        .collect(),
                    OffsetLayout::IndirectBranchTargets => {
                        nvinfo::parse_indirect_branch_targets(&e.payload)
                            .iter()
                            .map(|b| {
                                format!(
                                    "{:#x}->[{}]",
                                    b.branch_offset,
                                    b.targets
                                        .iter()
                                        .map(|t| format!("{t:#x}"))
                                        .collect::<Vec<_>>()
                                        .join(",")
                                )
                            })
                            .collect()
                    }
                    OffsetLayout::None => vec![],
                };
                println!("  {}: {}", e.name(nvinfo::Namespace::Info), offs.join(" "));
            }
        }
    }
}
