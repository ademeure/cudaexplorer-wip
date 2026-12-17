//! `sass serve`: the persistent JSONL server and its ops.

use super::*;
use regen_sass::assembler::budget;
use std::io::Read;
use std::time::Duration;

/// Wire `control` object to a Control, strictly: every non-null field must be
/// a non-negative u32 and unknown fields are refused, because a lenient parse
/// would put the default into the word (`{"stal": 8}` -> stall 1). Width and
/// legality are `Control::validate`'s job.
pub(super) fn control_from_json(v: &Value) -> Result<Control, String> {
    let obj = v
        .as_object()
        .ok_or_else(|| format!("control must be a JSON object, got {}", v))?;
    let mut c = Control::default();
    for (k, x) in obj {
        if x.is_null() {
            continue;
        }
        let n = x
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| {
                format!(
                    "control field '{}' = {} is not a non-negative integer that \
                     fits u32; refusing to silently substitute the default",
                    k, x
                )
            })?;
        match k.as_str() {
            "stall" => c.stall = n,
            "yield" => c.yield_ = n,
            "wr_barrier" => c.wr_barrier = n,
            "rd_barrier" => c.rd_barrier = n,
            "wait_mask" => c.wait_mask = n,
            other => {
                return Err(format!(
                    "unknown control field '{}'; the fields are stall, yield, \
                     wr_barrier, rd_barrier, wait_mask",
                    other
                ))
            }
        }
    }
    Ok(c)
}

/// Serve-protocol version, reported by the `caps` op. Bump when ops or wire
/// shapes change; proto 2 added the decode-side ops.
pub(super) const SERVE_PROTO: u64 = 2;

pub(super) const SERVE_OPS: [&str; 12] = [
    "asm",
    "caps",
    "condholds",
    "dec",
    "decparts",
    "decv",
    "modorder",
    "opdec",
    "opstr",
    "parse",
    "routedisq",
    "routen",
];

pub(super) fn run_serve(a: ServeArgs) -> Result<()> {
    let schema = load_schema(&a.schema, a.modifier_order.as_deref())?;
    let variants = schema
        .get("variants")
        .and_then(|x| x.as_object())
        .context("schema has no variants")?;
    // Owned so `modorder` can replace it; the Assembler snapshots its own copy.
    let mut order: Option<Value> = schema.get("_modifier_order").cloned();
    let resolver = Resolver::build(&schema);
    let asm = Assembler::lazy(&schema);

    // Not through the standard library's stdin and stdout: each has a buffer that lives as long as
    // the process and keeps the last bytes that went through it, so the text of one visitor's
    // request or reply stayed readable in a server that a guest's worker keeps (#6040). Only on
    // Unix, where the hosted service runs: elsewhere the standard library's two buffers stay.
    #[cfg(unix)]
    let (requests, replies) = (stdio(0), stdio(1));
    #[cfg(unix)]
    let (mut input, mut out) = (WipingReader::new(&*requests), &*replies);
    #[cfg(not(unix))]
    let (stdin, stdout) = (std::io::stdin(), std::io::stdout());
    #[cfg(not(unix))]
    let (mut input, mut out) = (WipingReader::new(stdin.lock()), stdout.lock());
    // From here on a visitor's text may be in memory: what is freed is zeroed, and so is the
    // stack after each reply.
    super::alloc_cap::wipe_freed();
    serve_loop(&mut input, &mut out, &asm, &resolver, variants, &mut order, None)?;
    Ok(())
}

/// Descriptor 0 or 1 as a file that is never closed, to read or write it with no buffer between.
#[cfg(unix)]
fn stdio(fd: i32) -> std::mem::ManuallyDrop<std::fs::File> {
    use std::os::fd::FromRawFd;
    // SAFETY: descriptors 0 and 1 stay open for the life of the process.
    std::mem::ManuallyDrop::new(unsafe { std::fs::File::from_raw_fd(fd) })
}

/// A buffered reader that zeroes each byte of its buffer once the byte has been consumed, so that
/// no request stays in the buffer after it was read. `std::io::BufReader` keeps what it read
/// until later input overwrites it.
pub(super) struct WipingReader<R> {
    inner: R,
    buf: Box<[u8]>,
    /// `buf[pos..end]` is read from `inner` and not consumed yet. Every other byte is zero.
    pos: usize,
    end: usize,
}

impl<R: Read> WipingReader<R> {
    pub(super) fn new(inner: R) -> Self {
        // The size of the standard library's buffer, which this replaces.
        Self { inner, buf: vec![0; 8 * 1024].into_boxed_slice(), pos: 0, end: 0 }
    }

    /// The whole buffer, for the test that looks for what a request left in it.
    #[cfg(test)]
    pub(super) fn buffer(&self) -> &[u8] {
        &self.buf
    }
}

impl<R: Read> Read for WipingReader<R> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let ready = self.fill_buf()?;
        let n = ready.len().min(out.len());
        out[..n].copy_from_slice(&ready[..n]);
        self.consume(n);
        Ok(n)
    }
}

impl<R: Read> BufRead for WipingReader<R> {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        if self.pos == self.end {
            (self.pos, self.end) = (0, 0);
            self.end = self.inner.read(&mut self.buf)?;
        }
        Ok(&self.buf[self.pos..self.end])
    }

    fn consume(&mut self, amount: usize) {
        let upto = self.pos.saturating_add(amount).min(self.end);
        let done = &mut self.buf[self.pos..upto];
        // SAFETY: `done` is a live slice of the buffer.
        unsafe { super::alloc_cap::wipe(done.as_mut_ptr(), done.len()) };
        self.pos = upto;
    }
}

/// What a child of `sass template` adds to the serve protocol: bounds on one request, so one
/// person cannot spend the box, and what it is.
pub(super) struct Limits {
    /// Bytes of a request line before its newline. A longer line ends the serve.
    pub line_cap: usize,
    /// CPU time one request may take, and the grace after it. At the deadline an alarm marks the
    /// assembler's budget spent (`budget.rs`), which answers with an error, and the grace later
    /// it ends the process. Only a template's child sets it, because the alarm acts on whoever
    /// arms it.
    pub cpu_deadline: Option<(Duration, Duration)>,
    /// The sha256 of the schema's bytes and of the engine binary, which `caps` then reports.
    pub identity: Option<(String, String)>,
}

/// Why `serve_loop` returned.
#[derive(Debug, PartialEq)]
pub(super) enum Ended {
    /// The input ended, or a line was empty.
    Input,
    /// A request line was over the cap. It was answered with an error and not read further.
    LongLine,
}

/// The next line, without its newline, or `None` at the end of the input. `Err` holds what was
/// read of a line that has more than `cap` bytes: the read stops there, whatever its length.
fn read_capped_line(input: &mut impl BufRead, cap: usize) -> std::io::Result<Option<Result<String, ()>>> {
    let mut buf = Vec::new();
    let read = input
        .by_ref()
        .take(cap as u64 + 1)
        .read_until(b'\n', &mut buf)?;
    if read == 0 {
        return Ok(None);
    }
    if buf.last() == Some(&b'\n') {
        buf.pop();
        if buf.last() == Some(&b'\r') {
            buf.pop();
        }
    } else if buf.len() > cap {
        return Ok(Some(Err(())));
    }
    String::from_utf8(buf)
        .map(|line| Some(Ok(line)))
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "request is not UTF-8"))
}

/// A child's `caps` answer also names its schema and its binary, so a worker whose own bytes
/// differ can tell.
fn with_identity(resp: String, identity: &(String, String)) -> String {
    match serde_json::from_str::<Value>(&resp) {
        Ok(Value::Object(mut caps)) if caps.contains_key("proto") => {
            caps.insert("schema_sha256".to_string(), json!(identity.0));
            caps.insert("engine_sha256".to_string(), json!(identity.1));
            Value::Object(caps).to_string()
        }
        _ => resp,
    }
}

/// Answer requests, one JSON line each, until the input ends or a line is empty. Without
/// `limits` this is `sass serve` as it always was.
pub(super) fn serve_loop(
    input: &mut impl BufRead,
    out: &mut impl Write,
    asm: &Assembler,
    resolver: &Resolver,
    variants: &serde_json::Map<String, Value>,
    order: &mut Option<Value>,
    limits: Option<&Limits>,
) -> Result<Ended> {
    loop {
        let line = match limits {
            None => input.by_ref().lines().next().transpose()?.map(Ok),
            Some(l) => read_capped_line(input, l.line_cap)?,
        };
        let (resp, ended) = match (line, limits) {
            (None, _) => return Ok(Ended::Input),
            (Some(Ok(line)), _) if line.trim().is_empty() => return Ok(Ended::Input),
            (Some(Ok(line)), None) => (handle_request(&line, asm, resolver, variants, order), None),
            (Some(Ok(line)), Some(l)) => {
                budget::mark_spent(false);
                if l.cpu_deadline.is_some() {
                    set_cpu_alarm(l.cpu_deadline);
                }
                let resp = handle_request(&line, asm, resolver, variants, order);
                if l.cpu_deadline.is_some() {
                    set_cpu_alarm(None);
                }
                budget::mark_spent(false);
                let caps = l.identity.as_ref().filter(|_| resp.starts_with("{\"ok\":true,\"proto\""));
                let resp = match caps {
                    Some(identity) => with_identity(resp, identity),
                    None => resp,
                };
                (resp, None)
            }
            (Some(Err(())), Some(l)) => (
                err_resp(format!("request line over {} bytes", l.line_cap)),
                Some(Ended::LongLine),
            ),
            (Some(Err(())), None) => unreachable!("only a capped read reports a long line"),
        };
        // The reply and its newline in one write, because `out` may be the bare descriptor.
        let mut resp = resp;
        resp.push('\n');
        let written = out.write_all(resp.as_bytes()).and_then(|()| out.flush());
        // In `sass serve` nothing of the request is left once its reply is out: the line went with
        // the match above, the reply goes here, and both are zeroed as they are freed.
        drop(resp);
        if super::alloc_cap::wiping() {
            wipe_stack();
        }
        written?;
        if let Some(ended) = ended {
            return Ok(ended);
        }
    }
}

/// Zero the 64 KiB of stack below the caller's frame, where the calls that parsed and answered the
/// last request left their locals (digits being formatted, a number being parsed). It does not
/// reach a call chain deeper than that, nor a local of code inlined into the caller.
#[inline(never)]
fn wipe_stack() {
    const BELOW: usize = 64 * 1024;
    let mut below = std::mem::MaybeUninit::<[u8; BELOW]>::uninit();
    // SAFETY: `below` is a live local of `BELOW` bytes.
    unsafe { super::alloc_cap::wipe(below.as_mut_ptr().cast(), BELOW) };
    std::hint::black_box(&mut below);
}

// The parse op's JSON: base name, predicate, head modifiers and the operand
// tree with each node tagged by class.

pub(super) fn lnode_json(n: &LNode) -> Value {
    match n {
        LNode::Reg {
            reg_type,
            ident,
            mods,
            ..
        } => json!({"class": "Reg", "reg_type": reg_type, "ident": ident, "mods": mods}),
        LNode::IntImm { value, mods } => json!({"class": "IntImm", "value": value, "mods": mods}),
        LNode::FloatImm { text } => json!({"class": "FloatImm", "text": text}),
        LNode::Addr { subs, mods } => json!({
            "class": "Addr",
            "subs": subs.iter().map(lnode_json).collect::<Vec<_>>(),
            "mods": mods,
        }),
        LNode::ConstMem {
            cx,
            bank,
            addr,
            mods,
        } => json!({
            "class": "ConstMem",
            "cx": cx,
            "bank": lnode_json(bank),
            "addr": lnode_json(addr),
            "mods": mods,
        }),
        LNode::Desc {
            g,
            idesc,
            bank,
            addr,
            mods,
        } => json!({
            "class": "Desc",
            "g": g,
            "idesc": idesc,
            "bank": lnode_json(bank),
            "addr": addr.as_deref().map(lnode_json),
            "mods": mods,
        }),
        LNode::Tmem { addr } => json!({"class": "Tmem", "addr": lnode_json(addr)}),
        LNode::Attr { addr } => json!({"class": "Attr", "addr": lnode_json(addr)}),
    }
}

pub(super) fn linst_json(inst: &LInst) -> Value {
    // `@[!][U]P<idx>` -> {ident, negated}.
    let predicate = inst.predicate.as_ref().map(|p| {
        let s = p.strip_prefix('@').unwrap_or(p);
        let (negated, ident) = match s.strip_prefix('!') {
            Some(rest) => (true, rest),
            None => (false, s),
        };
        json!({"ident": ident, "negated": negated})
    });
    json!({
        "base_name": inst.base_name,
        "predicate": predicate,
        "modifiers": inst.mods,
        "operands": inst.ops.iter().map(lnode_json).collect::<Vec<_>>(),
    })
}

pub(super) fn err_resp(msg: impl std::fmt::Display) -> String {
    json!({"ok": false, "error": msg.to_string()}).to_string()
}

/// Parse `"ics": ["<hex>", ...]`. One bad entry fails the whole request:
/// skipping it would misalign the response arrays.
pub(super) fn parse_ics(req: &Value) -> Result<Vec<u128>, String> {
    let arr = req
        .get("ics")
        .and_then(|x| x.as_array())
        .ok_or_else(|| "missing ics".to_string())?;
    arr.iter()
        .enumerate()
        .map(|(i, x)| {
            x.as_str()
                .and_then(parse_hex_ic)
                .ok_or_else(|| format!("bad hex at ics[{}]", i))
        })
        .collect()
}

/// Per-request `lossless` and `anchor` guards, restored when they drop.
pub(super) fn decode_guards(req: &Value) -> (Option<LosslessFiGuard>, FieldAnchorGuard) {
    let lossless = req
        .get("lossless")
        .and_then(|x| x.as_bool())
        .unwrap_or(false);
    let anchor = req.get("anchor").and_then(|x| x.as_bool());
    (
        lossless.then(LosslessFiGuard::new),
        FieldAnchorGuard::new(anchor),
    )
}

/// The request's inline `variant`; `Err` when present but not an object.
pub(super) fn inline_variant(req: &Value) -> Result<Option<&Value>, String> {
    match req.get("variant") {
        None | Some(Value::Null) => Ok(None),
        Some(v) if v.is_object() => Ok(Some(v)),
        Some(_) => Err("variant must be a JSON object".to_string()),
    }
}

pub(crate) fn handle_request(
    line: &str,
    asm: &Assembler,
    resolver: &Resolver,
    variants: &serde_json::Map<String, Value>,
    order: &mut Option<Value>,
) -> String {
    let req: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(e) => return err_resp(format!("bad request: {}", e)),
    };
    handle_op(&req, asm, resolver, variants, order).unwrap_or_else(err_resp)
}

/// One serve op; `Err(msg)` becomes `{"ok":false,"error":msg}`.
pub(super) fn handle_op(
    req: &Value,
    asm: &Assembler,
    resolver: &Resolver,
    variants: &serde_json::Map<String, Value>,
    order: &mut Option<Value>,
) -> Result<String, String> {
    Ok(match req.get("op").and_then(|x| x.as_str()) {
        Some("asm") => {
            let text = req.get("text").and_then(|x| x.as_str()).unwrap_or("");
            let control = match req
                .get("control")
                .filter(|c| !c.is_null())
                .map(control_from_json)
                .transpose()
            {
                Ok(c) => c,
                Err(why) => {
                    return Ok(json!({
                        "ok": false,
                        "error": format!("control word rejected for {:?}: {}", text, why),
                        "reasons": [why],
                    })
                    .to_string())
                }
            };
            // A present reuse nibble must be an integer 0..=15, never masked.
            let reuse = match req.get("reuse").filter(|x| !x.is_null()) {
                None => None,
                Some(x) => match x.as_u64().filter(|&r| r <= 0xF) {
                    Some(r) => Some(r as u32),
                    None => {
                        let why = format!("reuse nibble {} is not an integer 0..15", x);
                        return Ok(json!({
                            "ok": false,
                            "error": format!("control word rejected for {:?}: {}", text, why),
                            "reasons": [why],
                        })
                        .to_string());
                    }
                },
            };
            // Optional candidate exclusion for the oracle-retry loop (`assemble_excluding`).
            let exclude: Vec<String> = req
                .get("exclude")
                .and_then(|x| x.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            match asm.assemble_excluding(text, control, reuse, &exclude) {
                Ok(r) => json!({
                    "ok": true,
                    "ic": format!("{:032x}", r.ic),
                    "vk": r.vk,
                    "builder_vk": r.builder_vk,
                    "cand": r.cand,
                    "sass": r.sass,
                })
                .to_string(),
                Err(e) => json!({"ok": false, "error": e.msg, "reasons": e.reasons}).to_string(),
            }
        }
        Some("parse") => {
            let text = req.get("text").and_then(|x| x.as_str()).unwrap_or("");
            let inst = parse_legacy(text).ok_or_else(|| "parse failed".to_string())?;
            json!({"ok": true, "inst": linst_json(&inst)}).to_string()
        }
        Some("dec") => {
            let hex = req.get("hex").and_then(|x| x.as_str()).unwrap_or("");
            let ic = parse_hex_ic(hex).ok_or_else(|| "bad hex".to_string())?;
            let _guards = decode_guards(req);
            let (vk, v) =
                route(resolver, variants, ic).ok_or_else(|| "unroutable".to_string())?;
            let sass = decode_with_variant(v, ic, order.as_ref());
            json!({"ok": true, "vk": vk, "sass": sass}).to_string()
        }
        Some("caps") => json!({"ok": true, "proto": SERVE_PROTO, "ops": SERVE_OPS}).to_string(),
        Some("decv") => {
            // With an inline `variant`, decode every IC against it (the learner path: no
            // schema respawn). Without, route each IC; unroutable entries are null in
            // both arrays.
            let ics = parse_ics(req)?;
            let _guards = decode_guards(req);
            match inline_variant(req)? {
                Some(var) => {
                    let sass: Vec<Value> = ics
                        .iter()
                        .map(|&ic| json!(decode_with_variant(var, ic, order.as_ref())))
                        .collect();
                    json!({"ok": true, "sass": sass}).to_string()
                }
                None => {
                    let mut sass: Vec<Value> = Vec::with_capacity(ics.len());
                    let mut vks: Vec<Value> = Vec::with_capacity(ics.len());
                    for &ic in &ics {
                        match route(resolver, variants, ic) {
                            Some((vk, v)) => {
                                sass.push(json!(decode_with_variant(v, ic, order.as_ref())));
                                vks.push(json!(vk));
                            }
                            None => {
                                sass.push(Value::Null);
                                vks.push(Value::Null);
                            }
                        }
                    }
                    json!({"ok": true, "sass": sass, "vks": vks}).to_string()
                }
            }
        }
        Some("routen") => {
            let ics = parse_ics(req)?;
            let vks: Vec<Value> = ics
                .iter()
                .map(|&ic| resolver.find(ic).map_or(Value::Null, |vk| json!(vk)))
                .collect();
            json!({"ok": true, "vks": vks}).to_string()
        }
        Some("decparts") => {
            // Structured decode per IC: {vk, pred, base_name, mods, operands, sass}.
            let ics = parse_ics(req)?;
            let _guards = decode_guards(req);
            let inline = inline_variant(req)?;
            let mut parts: Vec<Value> = Vec::with_capacity(ics.len());
            for &ic in &ics {
                let (vk, var): (Value, Option<&Value>) = match inline {
                    Some(v) => (Value::Null, Some(v)),
                    None => match resolver.find(ic) {
                        Some(vk) => (json!(vk), variants.get(vk)),
                        None => (Value::Null, None),
                    },
                };
                match var {
                    Some(v) => {
                        let p = decode_parts_with_variant(v, ic, order.as_ref());
                        parts.push(json!({
                            "vk": vk,
                            "pred": if p.pred.is_empty() { Value::Null } else { json!(p.pred) },
                            "base_name": p.base_name,
                            "mods": p.mods,
                            "operands": p.operands.iter()
                                .map(|o| json!({"text": o.text, "sep": o.sep}))
                                .collect::<Vec<_>>(),
                            "sass": p.render(),
                        }));
                    }
                    None => parts.push(Value::Null),
                }
            }
            json!({"ok": true, "parts": parts}).to_string()
        }
        Some("condholds") => {
            let var = inline_variant(req)?
                .ok_or_else(|| "condholds needs a variant object".to_string())?;
            let ics = parse_ics(req)?;
            let when = req.get("when").cloned().unwrap_or_else(|| json!([]));
            let holds: Vec<bool> = ics
                .iter()
                .map(|&ic| conditional_modifier_holds(var, ic, &when))
                .collect();
            json!({"ok": true, "holds": holds}).to_string()
        }
        Some("opstr") => {
            // Modes: {"operand", "variant"?}, {"sub"} or {"base": {...}}, where `base`
            // ics carry raw field values.
            let ics = parse_ics(req)?;
            let _guards = decode_guards(req);
            let base_name = req.get("base_name").and_then(|x| x.as_str()).unwrap_or("");
            let texts: Vec<Value> = if let Some(b) = req.get("base").filter(|b| b.is_object()) {
                let kind = b.get("kind").and_then(|x| x.as_str()).unwrap_or("?");
                let length = b.get("length").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
                let imm_signed = b.get("imm_signed").and_then(|x| x.as_bool());
                let f64hi = b
                    .get("force_double_hi")
                    .and_then(|x| x.as_bool())
                    .unwrap_or(false);
                let bf16 = b.get("bf16").and_then(|x| x.as_bool()).unwrap_or(false);
                ics.iter()
                    .map(|&v| {
                        json!(render_base(
                            kind, v, length, base_name, imm_signed, f64hi, bf16
                        ))
                    })
                    .collect()
            } else if let Some(su) = req.get("sub").filter(|s| s.is_object()) {
                ics.iter()
                    .map(|&ic| json!(render_sub(su, ic, base_name)))
                    .collect()
            } else if let Some(o) = req.get("operand").filter(|o| o.is_object()) {
                let var = inline_variant(req)?;
                ics.iter()
                    .map(|&ic| json!(operand_str_ctx(o, var, ic, base_name)))
                    .collect()
            } else {
                return Err("opstr needs an operand, sub, or base object".to_string());
            };
            json!({"ok": true, "texts": texts}).to_string()
        }
        Some("opdec") => {
            let o = req
                .get("operand")
                .filter(|o| o.is_object())
                .ok_or_else(|| "opdec needs an operand object".to_string())?;
            let var = inline_variant(req)?
                .ok_or_else(|| "opdec needs a variant object".to_string())?;
            let ics = parse_ics(req)?;
            let dec: Vec<bool> = ics
                .iter()
                .map(|&ic| operand_decorated(o, var, ic))
                .collect();
            json!({"ok": true, "dec": dec}).to_string()
        }
        Some("routedisq") => {
            // Shares the Resolver's implementation, so clients cannot disagree with routing.
            let var = inline_variant(req)?
                .ok_or_else(|| "routedisq needs a variant object".to_string())?;
            let ics = parse_ics(req)?;
            let disq: Vec<bool> = ics
                .iter()
                .map(|&ic| routing_disqualified(var, ic))
                .collect();
            json!({"ok": true, "disq": disq}).to_string()
        }
        Some("modorder") => {
            // With `"table"`: replace (or null to clear) the server-side order table.
            // Without: query the effective order for an inline `variant` or a `mnemonic`.
            if let Some(t) = req.get("table") {
                return match t {
                    Value::Null => {
                        *order = None;
                        Ok(json!({"ok": true}).to_string())
                    }
                    // The shape the decoder reads: each mnemonic's modifiers, in order.
                    Value::Object(m)
                        if m.values().all(|v| {
                            v.as_array()
                                .is_some_and(|a| a.iter().all(|x| x.is_string()))
                        }) =>
                    {
                        *order = Some(t.clone());
                        Ok(json!({"ok": true}).to_string())
                    }
                    Value::Object(_) => Err(
                        "table must map each mnemonic to an array of modifier strings".to_string(),
                    ),
                    _ => Err("table must be a JSON object or null".to_string()),
                };
            }
            let table_lookup = |mn: &str| -> Option<Value> {
                order
                    .as_ref()
                    .and_then(|m| m.get(mn))
                    .and_then(|x| x.as_array())
                    .map(|a| Value::Array(a.clone()))
            };
            let by_table = |mn: &str| match table_lookup(mn) {
                Some(o) => json!({"ok": true, "order": o, "source": "table"}).to_string(),
                None => json!({"ok": true, "order": Value::Null, "source": "none"}).to_string(),
            };
            match inline_variant(req)? {
                Some(var) => {
                    // As `order_modifiers`: a per-variant array, even empty, wins over the table.
                    if let Some(pv) = var.get("modifier_order").and_then(|x| x.as_array()) {
                        json!({"ok": true, "order": pv, "source": "variant"}).to_string()
                    } else {
                        by_table(var.get("base_name").and_then(|x| x.as_str()).unwrap_or(""))
                    }
                }
                None => match req.get("mnemonic").and_then(|x| x.as_str()) {
                    Some(mn) => by_table(mn),
                    None => return Err("modorder needs table, variant, or mnemonic".to_string()),
                },
            }
        }
        _ => return Err("unknown op".to_string()),
    })
}
