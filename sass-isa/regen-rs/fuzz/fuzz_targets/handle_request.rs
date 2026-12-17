//! One request line of the serve protocol, as a template's child answers it: any bytes a
//! person can send that fit on a line. A crash, a hang past the request deadline, or an
//! answer that is not one line of JSON is a finding.
#![no_main]
#![allow(dead_code, unused_imports)]

use libfuzzer_sys::fuzz_target;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

#[path = "../../crates/bin/src/bin/sass.rs"]
mod sass;
#[path = "schema.rs"]
mod schema;

struct Engine {
    asm: regen_sass::assembler::Assembler<'static>,
    resolver: regen_core::Resolver<'static>,
    variants: &'static serde_json::Map<String, serde_json::Value>,
}

fn engine() -> &'static Engine {
    static ENGINE: OnceLock<Engine> = OnceLock::new();
    ENGINE.get_or_init(|| {
        let schema = schema::load();
        Engine {
            asm: regen_sass::assembler::Assembler::new(schema),
            resolver: regen_core::Resolver::build(schema),
            variants: schema["variants"].as_object().expect("schema has no variants"),
        }
    })
}

fuzz_target!(|data: &[u8]| {
    // The serve loop hands `handle_request` one UTF-8 line with no newline in it.
    let Ok(line) = std::str::from_utf8(data) else { return };
    if line.contains('\n') {
        return;
    }
    let e = engine();
    // A fresh modifier order for each input, so that an input reproduces alone.
    let mut order = e.asm.schema.get("_modifier_order").cloned();
    let deadline = Some(Instant::now() + Duration::from_secs(10));
    let answer = regen_sass::assembler::budget::with_row_deadline(deadline, || {
        sass::serve::handle_request(line, &e.asm, &e.resolver, e.variants, &mut order)
    });
    assert!(!answer.contains('\n'), "an answer of more than one line");
    let parsed: serde_json::Value = serde_json::from_str(&answer).expect("an answer that is not JSON");
    assert!(parsed["ok"].is_boolean(), "an answer with no ok: {answer}");
});
