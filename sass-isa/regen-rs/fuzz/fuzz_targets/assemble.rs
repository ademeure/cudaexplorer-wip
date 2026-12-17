//! The assembler on any text, which is what the `asm` op hands it. A crash or a hang past the
//! deadline is a finding. A word it returns must decode: the assembler accepts on self-decode.
#![no_main]

use libfuzzer_sys::fuzz_target;
use regen_sass::assembler::{budget, Assembler};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

#[path = "schema.rs"]
mod schema;

fn assembler() -> &'static Assembler<'static> {
    static ASM: OnceLock<Assembler<'static>> = OnceLock::new();
    ASM.get_or_init(|| Assembler::new(schema::load()))
}

fuzz_target!(|data: &[u8]| {
    let Ok(text) = std::str::from_utf8(data) else { return };
    let asm = assembler();
    let deadline = Some(Instant::now() + Duration::from_secs(10));
    if let Ok(done) = budget::with_row_deadline(deadline, || asm.assemble(text, None, None)) {
        assert!(!done.sass.is_empty(), "a word with no text for {text:?}");
    }
});
