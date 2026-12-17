use super::*;

/// tests/sass_cli.rs `decode_matches_fixture` sizes its stream to cross one batch.
#[test]
fn decode_batch_is_what_the_cli_test_crosses() {
    assert_eq!(DECODE_BATCH, 8192);
}

#[test]
fn control_from_json_is_strict() {
    let ok = control_from_json(&json!({"stall": 8, "yield": 1, "wait_mask": 3})).unwrap();
    assert_eq!((ok.stall, ok.yield_, ok.wait_mask), (8, 1, 3));
    assert_eq!((ok.wr_barrier, ok.rd_barrier), (7, 7), "absent fields keep defaults");
    // null means absent: a client sends null for "unset".
    let ok = control_from_json(&json!({"stall": null})).unwrap();
    assert_eq!(ok.stall, 1);
    // A lenient parse would substitute the default for each of these.
    for bad in [
        json!({"stall": -1}),
        json!({"stall": "3"}),
        json!({"stall": 1.5}),
        json!({"stall": 4294967296u64}),
        json!({"stal": 8}),
        json!(7),
    ] {
        let why = control_from_json(&bad).unwrap_err();
        assert!(!why.is_empty(), "{}", bad);
    }
    // Width and yield/stall legality are refused later, by validate().
    let c = control_from_json(&json!({"stall": 13, "yield": 1})).unwrap();
    assert!(c.validate().is_err());
    let c = control_from_json(&json!({"stall": 16})).unwrap();
    assert!(c.validate().is_err());
}

/// MOVT (R, I16, one modifier group, conditional .MOV on imm==0, pred [12,4])
/// and a disqualifiable sibling on the same opcode window.
fn tiny_schema() -> Value {
    json!({
        "variants": {
            "MOVT_R_I": {
                "base_name": "MOVT",
                "opcode": {"start": 0, "len": 12, "value": 0x123},
                "predicate": {"start": 12, "len": 4},
                "operands": [
                    {"kind": "R", "bits": [[16, 8]]},
                    {"kind": "I", "bits": [[32, 16]], "imm_signed": false}
                ],
                "modifier_groups": [
                    {"start": 60, "len": 1, "values": {"0": "", "1": "X"}}
                ],
                "conditional_modifiers": [
                    {"token": "MOV", "when": [{"op_index": 1, "equals": 0}]}
                ],
                "gold_rows": 1
            },
            "ALTT": {
                "base_name": "ALTT",
                "opcode": {"start": 0, "len": 12, "value": 0x124},
                "routing_disqualify": [{"field": [70, 1], "equals": 1}],
                "operands": [],
                "gold_rows": 1
            }
        },
        "_modifier_order": {"MOVT": ["MOV", "X"]}
    })
}

struct Serve {
    schema: Value,
    order: Option<Value>,
}
impl Serve {
    fn new() -> Self {
        let schema = tiny_schema();
        let order = schema.get("_modifier_order").cloned();
        Serve { schema, order }
    }
    fn req(&mut self, req: Value) -> Value {
        let asm = Assembler::new(&self.schema);
        let resolver = Resolver::build(&self.schema);
        let variants = self
            .schema
            .get("variants")
            .and_then(|x| x.as_object())
            .unwrap();
        let resp = handle_request(&req.to_string(), &asm, &resolver, variants, &mut self.order);
        serde_json::from_str(&resp).unwrap()
    }
}

fn ic_movt(imm: u128, x_bit: bool, pred: u128) -> String {
    let mut ic: u128 = 0x123 | (pred << 12) | (5 << 16) | (imm << 32);
    if x_bit {
        ic |= 1 << 60;
    }
    format!("{:032x}", ic)
}

#[test]
fn caps_versioned_and_sorted() {
    let mut s = Serve::new();
    let r = s.req(json!({"op": "caps"}));
    assert_eq!(r["ok"], json!(true));
    assert_eq!(r["proto"], json!(SERVE_PROTO));
    let ops: Vec<&str> = r["ops"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap())
        .collect();
    let mut sorted = ops.clone();
    sorted.sort_unstable();
    assert_eq!(ops, sorted, "caps op list must be deterministic (sorted)");
    for needed in [
        "decv",
        "routen",
        "decparts",
        "condholds",
        "routedisq",
        "modorder",
        "opstr",
        "opdec",
    ] {
        assert!(ops.contains(&needed), "missing op {needed}");
    }
}

#[test]
fn routen_batch_routes_and_nulls() {
    let mut s = Serve::new();
    let r = s.req(json!({"op": "routen",
        "ics": [ic_movt(7, true, 7), "124", format!("{:x}", 0x124u128 | (1u128 << 70)), "fff"]}));
    assert_eq!(r["ok"], json!(true));
    assert_eq!(
        r["vks"],
        json!(["MOVT_R_I", "ALTT", Value::Null, Value::Null]),
        "routed / routed / disqualified / no-opcode"
    );
}

#[test]
fn decv_routing_mode_matches_dec() {
    let mut s = Serve::new();
    let hex = ic_movt(7, true, 7);
    let dec = s.req(json!({"op": "dec", "hex": hex, "lossless": false}));
    assert_eq!(dec["ok"], json!(true));
    let r = s.req(json!({"op": "decv", "ics": [hex, "0"]}));
    assert_eq!(r["ok"], json!(true));
    assert_eq!(r["sass"][0], dec["sass"]);
    assert_eq!(r["vks"], json!(["MOVT_R_I", Value::Null]));
    assert_eq!(r["sass"][1], Value::Null);
    assert_eq!(dec["sass"], json!("MOVT.X R5, 0x7;"));
}

#[test]
fn decv_inline_variant_override() {
    let mut s = Serve::new();
    // Decode against a variant the schema file has never seen.
    let mut var = tiny_schema()["variants"]["MOVT_R_I"].clone();
    var["modifier_groups"][0]["values"]["1"] = json!("Y");
    let r = s.req(json!({"op": "decv", "variant": var, "ics": [ic_movt(0, true, 7)]}));
    assert_eq!(r["ok"], json!(true));
    // imm==0 also fires the conditional .MOV.
    assert_eq!(r["sass"], json!(["MOVT.MOV.Y R5, 0x0;"]));
    assert!(r.get("vks").is_none(), "inline-variant mode has no vks");
}

#[test]
fn decv_bad_hex_fails_whole_request() {
    let mut s = Serve::new();
    let r = s.req(json!({"op": "decv", "ics": ["123", "zz"]}));
    assert_eq!(r["ok"], json!(false));
    assert_eq!(r["error"], json!("bad hex at ics[1]"));
}

#[test]
fn decparts_structure_and_render_agree() {
    let mut s = Serve::new();
    let hex = ic_movt(0, true, 2); // pred=@P2, cond .MOV fires, X fires
    let r = s.req(json!({"op": "decparts", "ics": [hex, "0"]}));
    assert_eq!(r["ok"], json!(true));
    let p = &r["parts"][0];
    assert_eq!(p["vk"], json!("MOVT_R_I"));
    assert_eq!(p["pred"], json!("@P2"));
    assert_eq!(p["base_name"], json!("MOVT"));
    assert_eq!(p["mods"], json!(["MOV", "X"]));
    assert_eq!(p["operands"][0]["text"], json!("R5"));
    assert_eq!(p["operands"][1]["text"], json!("0x0"));
    assert_eq!(p["operands"][1]["sep"], json!(", "));
    assert_eq!(p["sass"], json!("@P2 MOVT.MOV.X R5, 0x0;"));
    assert_eq!(r["parts"][1], Value::Null, "unroutable -> null entry");
    // parts.sass must equal the plain decode of the same IC.
    let dec = s.req(json!({"op": "dec", "hex": hex, "lossless": false}));
    assert_eq!(p["sass"], dec["sass"]);
}

#[test]
fn condholds_batch() {
    let mut s = Serve::new();
    let var = tiny_schema()["variants"]["MOVT_R_I"].clone();
    let r = s.req(json!({"op": "condholds", "variant": var,
        "when": [{"op_index": 1, "equals": 0}],
        "ics": [ic_movt(0, false, 7), ic_movt(7, false, 7)]}));
    assert_eq!(r["ok"], json!(true));
    assert_eq!(r["holds"], json!([true, false]));
    // missing variant is a loud error
    let r = s.req(json!({"op": "condholds", "when": [], "ics": ["0"]}));
    assert_eq!(r["ok"], json!(false));
}

#[test]
fn routedisq_batch() {
    let mut s = Serve::new();
    let var = tiny_schema()["variants"]["ALTT"].clone();
    let r = s.req(json!({"op": "routedisq", "variant": var,
        "ics": ["124", format!("{:x}", 0x124u128 | (1u128 << 70))]}));
    assert_eq!(r["ok"], json!(true));
    assert_eq!(r["disq"], json!([false, true]));
}

#[test]
fn opstr_three_modes() {
    let mut s = Serve::new();
    let var = tiny_schema()["variants"]["MOVT_R_I"].clone();
    // operand mode: render the R operand of MOVT for two ICs (R5, R9).
    let o = var["operands"][0].clone();
    let r = s.req(json!({"op": "opstr", "operand": o, "variant": var,
        "base_name": "MOVT",
        "ics": [ic_movt(0, false, 7), format!("{:032x}", 0x123u128 | (7 << 12) | (9 << 16))]}));
    assert_eq!(r["ok"], json!(true));
    assert_eq!(r["texts"], json!(["R5", "R9"]));
    // sub mode: an imm sub-operand token.
    let r = s.req(json!({"op": "opstr",
        "sub": {"kind": "I", "bits": [[32, 16]], "role": "imm"},
        "ics": [format!("{:032x}", 0x380u128 << 32)]}));
    assert_eq!(r["texts"], json!(["0x380"]));
    // base mode: `ics` carry raw field VALUES.
    let r = s.req(json!({"op": "opstr",
        "base": {"kind": "R", "length": 8}, "ics": ["5", "ff"]}));
    assert_eq!(r["texts"], json!(["R5", "RZ"]));
    // no mode object is a loud error
    let r = s.req(json!({"op": "opstr", "ics": ["0"]}));
    assert_eq!(r["ok"], json!(false));
}

#[test]
fn opdec_batch() {
    let mut s = Serve::new();
    let var = tiny_schema()["variants"]["MOVT_R_I"].clone();
    // A bare R operand is not decorated; one with a live group value is.
    let bare = var["operands"][0].clone();
    let ic = ic_movt(0, true, 7);
    let r = s.req(json!({"op": "opdec", "operand": bare, "variant": var,
        "ics": [ic.clone()]}));
    assert_eq!(r["ok"], json!(true));
    assert_eq!(r["dec"], json!([false]));
    let deco = json!({"kind": "R", "bits": [[16, 8]],
        "modifier_group": {"start": 60, "len": 1,
                           "values": {"0": "", "1": "H1"}}});
    let r = s.req(json!({"op": "opdec", "operand": deco, "variant": var,
        "ics": [ic, ic_movt(0, false, 7)]}));
    assert_eq!(r["dec"], json!([true, false]));
    // missing variant is a loud error
    let r = s.req(json!({"op": "opdec", "operand": bare, "ics": ["0"]}));
    assert_eq!(r["ok"], json!(false));
}

#[test]
fn modorder_set_query_and_effect() {
    let mut s = Serve::new();
    // query via mnemonic (table source)
    let r = s.req(json!({"op": "modorder", "mnemonic": "MOVT"}));
    assert_eq!(r["order"], json!(["MOV", "X"]));
    assert_eq!(r["source"], json!("table"));
    let r = s.req(json!({"op": "modorder", "mnemonic": "NOPE"}));
    assert_eq!(r["order"], Value::Null);
    assert_eq!(r["source"], json!("none"));
    // query via inline variant: per-variant list wins over the table
    let mut var = tiny_schema()["variants"]["MOVT_R_I"].clone();
    var["modifier_order"] = json!(["X", "MOV"]);
    let r = s.req(json!({"op": "modorder", "variant": var}));
    assert_eq!(r["order"], json!(["X", "MOV"]));
    assert_eq!(r["source"], json!("variant"));
    // set a REVERSED table and observe the decode order flip
    let hex = ic_movt(0, true, 7);
    let before = s.req(json!({"op": "dec", "hex": hex, "lossless": false}));
    assert_eq!(before["sass"], json!("MOVT.MOV.X R5, 0x0;"));
    let r = s.req(json!({"op": "modorder", "table": {"MOVT": ["X", "MOV"]}}));
    assert_eq!(r["ok"], json!(true));
    let after = s.req(json!({"op": "dec", "hex": hex, "lossless": false}));
    assert_eq!(after["sass"], json!("MOVT.X.MOV R5, 0x0;"));
    // clear the table -> gathered order (MOV from cond, then X)
    let r = s.req(json!({"op": "modorder", "table": Value::Null}));
    assert_eq!(r["ok"], json!(true));
    let cleared = s.req(json!({"op": "dec", "hex": hex, "lossless": false}));
    assert_eq!(cleared["sass"], json!("MOVT.X.MOV R5, 0x0;"));
}

/// What `serve_loop` writes for `input`, under `limits`, through the reader that `sass serve` and
/// a template's child read their requests with.
fn served(input: &[u8], limits: Option<&Limits>) -> Result<(Vec<String>, Ended)> {
    let schema = tiny_schema();
    let mut order = schema.get("_modifier_order").cloned();
    let mut out = Vec::new();
    let ended = serve_loop(
        &mut WipingReader::new(std::io::Cursor::new(input)),
        &mut out,
        &Assembler::new(&schema),
        &Resolver::build(&schema),
        schema["variants"].as_object().unwrap(),
        &mut order,
        limits,
    )?;
    Ok((String::from_utf8(out).unwrap().lines().map(String::from).collect(), ended))
}

/// Limits without the CPU alarm, which only a template's child may arm.
fn limits(line_cap: usize) -> Limits {
    Limits {
        line_cap,
        cpu_deadline: None,
        identity: None,
    }
}

fn handle_caps() -> String {
    served(b"{\"op\":\"caps\"}\n", None).unwrap().0.remove(0)
}

#[test]
fn a_line_over_the_cap_is_answered_with_an_error_and_ends_the_serve() {
    let caps = "{\"op\":\"caps\"}";
    let ok = handle_caps();
    let ok = ok.as_str();
    let over = "{\"ok\":false,\"error\":\"request line over 13 bytes\"}";
    let l = limits(caps.len());
    let serve = |input: String| served(input.as_bytes(), Some(&l)).unwrap();
    assert_eq!(serve(format!("{caps}\n{caps}\n{caps}")), (vec![ok.to_string(); 3], Ended::Input));
    let long = format!("{caps} ");
    let refused = |answers: &[&str]| (answers.iter().map(|a| a.to_string()).collect::<Vec<_>>(), Ended::LongLine);
    assert_eq!(serve(format!("{long}\n{caps}\n")), refused(&[over]), "nothing after a long line is read");
    assert_eq!(serve(format!("{caps}\n{}", "x".repeat(100_000))), refused(&[ok, over]));
    // A carriage return before the newline counts toward the cap, and is not part of the request.
    assert_eq!(serve(format!("{caps}\r\n")), refused(&[over]));
    let crlf = served(format!("{caps}\r\n").as_bytes(), Some(&limits(caps.len() + 1)));
    assert_eq!(crlf.unwrap(), (vec![ok.to_string()], Ended::Input));
    assert_eq!(serve(format!("{caps}\n\n{caps}\n")).0, [ok], "an empty line still ends the serve");
    // Without limits a line of any length is a request, as before.
    let padded = format!("{{\"op\":\"caps\",\"pad\":\"{}\"}}\n", "x".repeat(3 << 20));
    assert_eq!(served(padded.as_bytes(), None).unwrap().0, [ok]);
    assert!(served(b"\xff\xfe\n", Some(&l)).is_err(), "bytes that are not UTF-8 end the serve");
    assert!(served(b"\xff\xfe\n", None).is_err());
}

#[test]
fn a_spent_budget_answers_an_error_and_the_next_request_starts_afresh() {
    use regen_sass::assembler::budget;
    let schema = tiny_schema();
    let asm = Assembler::new(&schema);
    let resolver = Resolver::build(&schema);
    let variants = schema["variants"].as_object().unwrap();
    let request = "{\"op\":\"asm\",\"text\":\"MOVT.X R5, 0x7;\"}";
    // What the CPU alarm's handler does in the middle of a request.
    budget::mark_spent(true);
    let spent: Value = serde_json::from_str(&handle_request(request, &asm, &resolver, variants, &mut None)).unwrap();
    assert_eq!(spent["ok"], json!(false));
    assert_eq!(spent["reasons"], json!(["budget"]));
    // The serve loop clears the mark before each request, so one spent request costs no other.
    let line = format!("{request}\n");
    let (answers, _) = served(line.as_bytes(), Some(&limits(1 << 20))).unwrap();
    assert!(answers[0].contains("\"ok\":true"), "{}", answers[0]);
    assert_eq!(answers, served(line.as_bytes(), None).unwrap().0);
    assert!(!budget::mark_spent(false), "the serve loop leaves the mark cleared");
}

#[test]
fn a_childs_caps_names_its_schema_and_its_binary() {
    let l = Limits {
        identity: Some(("schema-hash".to_string(), "engine-hash".to_string())),
        ..limits(1 << 20)
    };
    let input = b"{\"op\":\"caps\"}\n{\"op\":\"modorder\",\"mnemonic\":\"MOVT\"}\n";
    let (answers, _) = served(input, Some(&l)).unwrap();
    let plain = served(input, None).unwrap().0;
    let caps: Value = serde_json::from_str(&answers[0]).unwrap();
    assert_eq!(caps["schema_sha256"], json!("schema-hash"));
    assert_eq!(caps["engine_sha256"], json!("engine-hash"));
    let mut without = caps.clone();
    without.as_object_mut().unwrap().shift_remove("schema_sha256");
    without.as_object_mut().unwrap().shift_remove("engine_sha256");
    assert_eq!(without.to_string(), plain[0], "caps is otherwise the private engine's");
    assert_eq!(answers[1], plain[1], "no other answer changes");
}

#[test]
fn modorder_refuses_a_table_of_another_shape() {
    let mut s = Serve::new();
    let hex = ic_movt(0, true, 7);
    for table in [
        json!({"MOVT": "X"}),
        json!({"MOVT": ["X", 1]}),
        json!({"MOVT": ["X"], "ALTT": {"X": 1}}),
        json!({"MOVT": null}),
        json!(["X"]),
        json!("X"),
    ] {
        let r = s.req(json!({"op": "modorder", "table": table}));
        assert_eq!(r["ok"], json!(false), "{table}");
        // A refused table changes nothing.
        let dec = s.req(json!({"op": "dec", "hex": hex}));
        assert_eq!(dec["sass"], json!("MOVT.MOV.X R5, 0x0;"), "{table}");
    }
    for table in [json!({}), json!({"MOVT": []}), json!({"MOVT": ["X", "MOV"], "ALTT": ["A"]})] {
        assert_eq!(s.req(json!({"op": "modorder", "table": table}))["ok"], json!(true), "{table}");
    }
}

use std::alloc::{GlobalAlloc, Layout, System};

/// An allocator that counts what a caller did wrong by the zeroing rule: a block given back while it
/// still held a byte that was not zero, and a call of its `realloc`, which may move a block and
/// keep the old bytes where nobody zeroes them.
#[derive(Default)]
struct WatchedFrees {
    freed: std::sync::atomic::AtomicUsize,
    freed_with_bytes: std::sync::atomic::AtomicUsize,
    reallocs: std::sync::atomic::AtomicUsize,
}

unsafe impl GlobalAlloc for WatchedFrees {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        use std::sync::atomic::Ordering::Relaxed;
        self.freed.fetch_add(1, Relaxed);
        if std::slice::from_raw_parts(ptr, layout.size()).iter().any(|&b| b != 0) {
            self.freed_with_bytes.fetch_add(1, Relaxed);
        }
        System.dealloc(ptr, layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        self.reallocs.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        System.realloc(ptr, layout, new_size)
    }
}

#[test]
fn a_block_is_zeroed_before_the_allocator_gets_it_back() {
    use std::sync::atomic::Ordering::Relaxed;
    alloc_cap::wipe_freed();
    let capped = alloc_cap::Capped(WatchedFrees::default());
    let layout = |bytes| Layout::from_size_align(bytes, 16).unwrap();
    let all_set = |ptr: *mut u8, bytes| unsafe { std::slice::from_raw_parts(ptr, bytes).iter().all(|&b| b == 0xA5) };
    unsafe {
        // Grown, shrunk and freed: three blocks go back, each full of a visitor's bytes.
        let first = capped.alloc(layout(4096));
        first.write_bytes(0xA5, 4096);
        let grown = capped.realloc(first, layout(4096), 3 * 4096);
        assert!(all_set(grown, 4096), "a grown block keeps its contents");
        grown.add(4096).write_bytes(0xA5, 2 * 4096);
        let shrunk = capped.realloc(grown, layout(3 * 4096), 100);
        assert!(all_set(shrunk, 100), "a shrunk block keeps what fits");
        capped.dealloc(shrunk, layout(100));
    }
    let seen = &capped.0;
    assert_eq!(seen.freed.load(Relaxed), 3);
    assert_eq!(seen.freed_with_bytes.load(Relaxed), 0, "a block was freed with its bytes in it");
    assert_eq!(seen.reallocs.load(Relaxed), 0, "the inner realloc frees the old block unzeroed");
}

#[test]
fn a_line_that_was_read_leaves_nothing_in_the_readers_buffer() {
    let mut reader = WipingReader::new(std::io::Cursor::new(b"one SECRET request\nthe next\n".to_vec()));
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    assert_eq!(line, "one SECRET request\n");
    let held = String::from_utf8_lossy(reader.buffer()).into_owned();
    assert!(!held.contains("SECRET") && !held.contains("request"), "{held:?}");
    assert!(held.contains("the next\n"), "what nobody read yet is still there");
    line.clear();
    reader.read_line(&mut line).unwrap();
    assert_eq!(line, "the next\n");
    assert!(reader.buffer().iter().all(|&b| b == 0));
    assert_eq!(reader.read_line(&mut line).unwrap(), 0, "and the input ends as it did");
}
