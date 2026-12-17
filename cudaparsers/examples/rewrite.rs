// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

// Demonstrate the provenance-based rewrite API — the way an assembler drives it.
//
// The assembler knows, for every instruction in the NEW body, where it came
// from in the original kernel (its `origin`) or that it's brand new. From those
// origins `rewrite_kernel` rebuilds every structure that referenced an
// instruction by position: the `EIATTR_*_INSTR_OFFSETS` lists, indirect-branch
// targets, in-text symbols, and relocations. New instructions can declare which
// tables they join (e.g. a fresh EXIT → EIATTR_EXIT_INSTR_OFFSETS).
//
//     cargo run --example rewrite -- file.cubin kernel out.cubin
//
// This example prepends a NOP (a *new* instruction) and carries every original
// instruction across with its origin — the result is identical in spirit to a
// uniform splice, but expressed in the general provenance form.

use cuda_parsers::cubin::{Cubin, Instruction, ResourceEdit};

fn main() {
    let inp = std::env::args()
        .nth(1)
        .expect("usage: rewrite <in.cubin> <kernel> <out.cubin>");
    let kernel = std::env::args().nth(2).expect("kernel name");
    let outp = std::env::args().nth(3).expect("output path");

    let data = std::fs::read(&inp).unwrap();
    let cb0 = Cubin::parse(&data).unwrap();
    let k = cb0.kernel(&kernel).expect("kernel not found");
    let text = cb0.elf.sections[k.text_section].data.clone();
    assert!(text.len() >= 16 && text.len().is_multiple_of(16));

    // A real NOP, grabbed from the kernel's trailing padding.
    let nop = text[text.len() - 16..].to_vec();

    // Build the new body: a new NOP, then every original instruction tagged
    // with the offset it used to live at.
    let mut instrs = vec![Instruction::new(nop)];
    for off in (0..text.len()).step_by(16) {
        instrs.push(Instruction::moved(text[off..off + 16].to_vec(), off as u32));
    }

    let mut cb = Cubin::parse(&data).unwrap();
    // No resource change: a pure move doesn't alter registers/shared/stack.
    cb.rewrite_kernel(&kernel, &instrs, &ResourceEdit::default())
        .unwrap();

    let warnings = cb.validate();
    eprintln!(
        "{kernel}: {} -> {} bytes, {} validate warning(s)",
        text.len(),
        cb.kernel(&kernel).unwrap().size,
        warnings.len()
    );
    std::fs::write(&outp, cb.to_bytes()).unwrap();
}
