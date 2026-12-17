// Copyright (c) 2026 Aroun Demeure
// SPDX-License-Identifier: MIT
//! `libsass_engine`: `sass serve` inside the calling process, for `sass-isa/tools/sass_client.py`
//! (through `sass-isa/tools/sass_engine_native.py`).
//!
//! The library compiles the `sass` binary's own source as a module, as
//! `regen-rs/fuzz/fuzz_targets/handle_request.rs` does, and answers every request line with that
//! binary's `serve::handle_request`, so the library and `sass serve` share one dispatch.
//!
//! The C interface:
//!
//! - `sass_engine_abi_version()` returns `ABI_VERSION`. A caller refuses any other.
//! - `sass_engine_open_bytes(schema, len, &err)` loads a schema from its JSON bytes, as
//!   `sass serve --schema` loads the file, and returns an engine. It returns null, with the reason
//!   in `err`, when it cannot.
//! - `sass_engine_request(engine, text, len, &out_len, &err)` takes one or more request lines as
//!   `sass serve` reads them on its standard input: UTF-8, one JSON request per line, lines
//!   separated by `\n` (or `\r\n`), the last `\n` optional. It answers the lines in order and
//!   returns the reply lines as `sass serve` writes them, each ending in `\n`, with their byte count
//!   in `out_len` (null and 0 when there is none). A blank line ends `sass serve`, and here it ends
//!   the call with an error after the replies before it. Text that is not UTF-8 is refused whole,
//!   with no reply, where `sass serve` would answer the lines before the bad one: sass_client only
//!   sends `json.dumps` lines. When `err` comes back set, the engine
//!   stopped after the replies returned, because a request panicked or broke that framing, and the
//!   caller closes the engine and sends it nothing more. An engine whose request panicked refuses
//!   every later request.
//! - `sass_engine_close(engine)` frees an engine, `sass_engine_free_buf(buf, len)` a reply buffer
//!   and `sass_engine_free_str(err)` an error string.
//!
//! One mutex per engine serializes its requests, as `sass serve` answers one line at a time: a
//! `modorder` request changes the engine's modifier order.
#![allow(dead_code, unused_imports)]

use std::ffi::CString;
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex};

use regen_core::Resolver;
use regen_sass::assembler::Assembler;
use serde_json::{Map, Value};

// The `sass` binary's source: its `serve::handle_request` answers every request line.
#[path = "../../../regen-rs/crates/bin/src/bin/sass.rs"]
mod sass;

pub const ABI_VERSION: u32 = 2;

/// One loaded schema. Fields drop in their order, so `serve`, which borrows `schema`, goes first.
pub struct Engine {
    serve: Mutex<Serve>,
    schema: Arc<Value>,
}

/// What `sass serve` keeps for its life (`serve::run_serve`).
struct Serve {
    asm: Assembler<'static>,
    resolver: Resolver<'static>,
    variants: &'static Map<String, Value>,
    order: Option<Value>,
}

// A C caller may use an engine from any thread.
const _: fn() = || {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<Engine>();
};

impl Engine {
    /// `sass serve --schema`'s load (`load_schema`, then `run_serve`), from the schema's bytes.
    fn open(bytes: &[u8]) -> Result<Engine, String> {
        let schema = Arc::new(
            serde_json::from_slice::<Value>(bytes).map_err(|e| format!("parse the schema: {e}"))?,
        );
        // SAFETY: the value sits in the Arc's allocation, which never moves and is freed only when
        // `schema` drops, after `serve` (the field order of `Engine`).
        let s: &'static Value = unsafe { &*Arc::as_ptr(&schema) };
        let variants = s
            .get("variants")
            .and_then(|x| x.as_object())
            .ok_or("schema has no variants")?;
        let order = s.get("_modifier_order").cloned();
        let resolver = Resolver::build(s);
        let asm = Assembler::lazy(s);
        let serve = Mutex::new(Serve { asm, resolver, variants, order });
        Ok(Engine { serve, schema })
    }

    /// Appends to `out` the reply to each request line of `bytes`, as `serve::serve_loop` writes it.
    fn answer(&self, bytes: &[u8], out: &mut String) -> Result<(), String> {
        let text = std::str::from_utf8(bytes).map_err(|_| "the request is not UTF-8".to_string())?;
        // A request that panicked left the mutex poisoned.
        let mut serve = self
            .serve
            .lock()
            .map_err(|_| "the engine panicked in an earlier request".to_string())?;
        let s = &mut *serve;
        for line in text.lines() {
            if line.trim().is_empty() {
                return Err("a request line is blank".to_string());
            }
            let reply = sass::serve::handle_request(line, &s.asm, &s.resolver, s.variants, &mut s.order);
            out.push_str(&reply);
            out.push('\n');
        }
        Ok(())
    }
}

/// The `len` bytes at `ptr`.
unsafe fn bytes<'a>(ptr: *const u8, len: usize) -> Result<&'a [u8], String> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err("a null pointer with a length".to_string());
    }
    Ok(std::slice::from_raw_parts(ptr, len))
}

/// The text of a caught panic.
fn panicked(payload: &(dyn std::any::Any + Send)) -> String {
    let msg = payload
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "no message".to_string());
    format!("the engine panicked: {msg}")
}

/// Stores `why` at `err` as a C string for `sass_engine_free_str`, or null when there is none.
unsafe fn set_err(err: *mut *mut c_char, why: Option<String>) {
    if err.is_null() {
        return;
    }
    *err = match why {
        // A NUL inside would end the C string early.
        Some(why) => CString::new(why.replace('\0', "\\0")).map_or(std::ptr::null_mut(), CString::into_raw),
        None => std::ptr::null_mut(),
    };
}

/// The C interface's version (the module comment).
#[no_mangle]
pub extern "C" fn sass_engine_abi_version() -> u32 {
    ABI_VERSION
}

/// An engine on the schema's JSON bytes, or null with the reason in `err` (the module comment).
///
/// # Safety
/// `schema` is valid for `len` bytes, and `err` is null or valid for one write.
#[no_mangle]
pub unsafe extern "C" fn sass_engine_open_bytes(
    schema: *const u8,
    len: usize,
    err: *mut *mut c_char,
) -> *mut Engine {
    let opened = catch_unwind(AssertUnwindSafe(|| Engine::open(bytes(schema, len)?)))
        .unwrap_or_else(|p| Err(panicked(&*p)));
    match opened {
        Ok(engine) => {
            set_err(err, None);
            Box::into_raw(Box::new(engine))
        }
        Err(why) => {
            set_err(err, Some(why));
            std::ptr::null_mut()
        }
    }
}

/// The replies to the request lines in `text` (the module comment).
///
/// # Safety
/// `engine` came from `sass_engine_open_bytes` and is not closed, `text` is valid for `len` bytes,
/// `out_len` is valid for one write, and `err` is null or valid for one write.
#[no_mangle]
pub unsafe extern "C" fn sass_engine_request(
    engine: *const Engine,
    text: *const u8,
    len: usize,
    out_len: *mut usize,
    err: *mut *mut c_char,
) -> *mut u8 {
    let mut out = String::new();
    let answered = match engine.as_ref() {
        None => Err("a null engine".to_string()),
        Some(engine) => catch_unwind(AssertUnwindSafe(|| engine.answer(bytes(text, len)?, &mut out)))
            .unwrap_or_else(|p| Err(panicked(&*p))),
    };
    set_err(err, answered.err());
    let out = out.into_bytes().into_boxed_slice();
    *out_len = out.len();
    if out.is_empty() {
        std::ptr::null_mut()
    } else {
        Box::into_raw(out) as *mut u8
    }
}

/// Frees an engine.
///
/// # Safety
/// `engine` is null or came from `sass_engine_open_bytes`, and no other call is using it.
#[no_mangle]
pub unsafe extern "C" fn sass_engine_close(engine: *mut Engine) {
    if !engine.is_null() {
        // A drop that panics leaks what is left, rather than unwinding into C.
        let _ = catch_unwind(AssertUnwindSafe(|| drop(Box::from_raw(engine))));
    }
}

/// Frees a reply buffer.
///
/// # Safety
/// `buf` and `len` are what `sass_engine_request` returned, or `buf` is null.
#[no_mangle]
pub unsafe extern "C" fn sass_engine_free_buf(buf: *mut u8, len: usize) {
    if !buf.is_null() {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(buf, len)));
    }
}

/// Frees an error string.
///
/// # Safety
/// `s` is null or an error string this library returned.
#[no_mangle]
pub unsafe extern "C" fn sass_engine_free_str(s: *mut c_char) {
    if !s.is_null() {
        drop(CString::from_raw(s));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_refuses_a_schema_it_cannot_load() {
        for bad in [&b"{not json"[..], &br#"{"arch":"sm_89"}"#[..]] {
            let mut err = std::ptr::null_mut();
            let engine = unsafe { sass_engine_open_bytes(bad.as_ptr(), bad.len(), &mut err) };
            assert!(engine.is_null() && !err.is_null());
            unsafe { sass_engine_free_str(err) };
        }
    }

    #[test]
    fn a_request_answers_each_line_and_stops_at_a_blank_one() {
        let schema = br#"{"variants":{}}"#;
        let engine = unsafe { sass_engine_open_bytes(schema.as_ptr(), schema.len(), std::ptr::null_mut()) };
        assert!(!engine.is_null());
        // (reply lines, whether the engine stopped)
        let call = |text: &str| -> (Vec<Value>, bool) {
            let (mut len, mut err) = (0usize, std::ptr::null_mut());
            let buf = unsafe { sass_engine_request(engine, text.as_ptr(), text.len(), &mut len, &mut err) };
            let out: &[u8] = if buf.is_null() { &[] } else { unsafe { std::slice::from_raw_parts(buf, len) } };
            let replies = std::str::from_utf8(out)
                .unwrap()
                .lines()
                .map(|l| serde_json::from_str(l).unwrap())
                .collect();
            let stopped = !err.is_null();
            unsafe {
                sass_engine_free_buf(buf, len);
                sass_engine_free_str(err);
            }
            (replies, stopped)
        };
        let (replies, stopped) = call(concat!(
            r#"{"op":"caps"}"#, "\n",
            r#"{"op":"modorder","table":{"NOP":["A","B"]}}"#, "\n",
            r#"{"op":"modorder","mnemonic":"NOP"}"#, "\n",
        ));
        assert!(!stopped);
        assert_eq!(replies.len(), 3);
        assert_eq!(replies[0]["proto"], 2);
        assert_eq!(replies[2]["order"], serde_json::json!(["A", "B"]));
        let (replies, stopped) = call("{\"op\":\"caps\"}\n\n{\"op\":\"caps\"}\n");
        assert!(stopped);
        assert_eq!(replies.len(), 1);
        unsafe { sass_engine_close(engine) };
    }
}
