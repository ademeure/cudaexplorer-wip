// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

// Print the editor's checklist for a kernel: every place that stores a byte
// offset into the kernel's text (what a non-uniform edit must keep consistent),
// then run the consistency checker.
//
//     cargo run --example edit_sites -- file.cubin kernel_name

use cuda_parsers::cubin::Cubin;

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: edit_sites <file.cubin> <kernel>");
    let kernel = std::env::args()
        .nth(2)
        .expect("usage: edit_sites <file.cubin> <kernel>");
    let cb = Cubin::parse(&std::fs::read(&path).unwrap()).expect("parse cubin");

    println!("text-offset sites for kernel `{kernel}`:");
    println!("  (auto = fixed by replace_kernel_text from your offset map)\n");
    for s in cb.offset_sites(&kernel) {
        println!(
            "  {:#06x}  auto={:<5}  {:?}\n           {}",
            s.offset, s.auto_fixed, s.kind, s.detail
        );
    }

    let warnings = cb.validate();
    println!("\nvalidate(): {} warning(s)", warnings.len());
    for x in &warnings {
        println!("  ! {x}");
    }
}
