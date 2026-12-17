// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

// Inject a NOP at the start of a kernel (shifting all code +16 bytes), fixing
// up all metadata, and write the modified cubin. Demonstrates the modifier.
use cuda_parsers::cubin::Cubin;
fn main() {
    let inp = std::env::args().nth(1).unwrap();
    let kernel = std::env::args().nth(2).unwrap();
    let outp = std::env::args().nth(3).unwrap();
    let data = std::fs::read(&inp).unwrap();
    let mut cb = Cubin::parse(&data).unwrap();
    let k = cb.kernel(&kernel).expect("kernel not found");
    let text = cb.elf.sections[k.text_section].data.clone();
    assert!(text.len() >= 32);
    // Grab a real NOP from the section's trailing padding (last 16 bytes).
    let nop = text[text.len() - 16..].to_vec();
    eprintln!(
        "kernel {} text {} bytes, NOP = {:02x?}",
        kernel,
        text.len(),
        nop
    );
    // Prepend the NOP.
    let mut new_text = nop.clone();
    new_text.extend_from_slice(&text);
    // Splice: 16 bytes inserted at offset 0 -> every tracked offset += 16.
    cb.splice_kernel_text(&kernel, new_text, 0, 16).unwrap();
    let out = cb.to_bytes();
    std::fs::write(&outp, &out).unwrap();
    eprintln!("wrote {} ({} bytes)", outp, out.len());
}
