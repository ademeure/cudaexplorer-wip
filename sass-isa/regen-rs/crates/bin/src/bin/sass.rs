
//! `sass`: decode, assemble and serve over one loaded
//! schema. `decode`/`assemble`/`serve` load the schema once and reuse the
//! decoder, Resolver and Assembler for every request.

#[path = "sass/alloc_cap.rs"]
mod alloc_cap;
#[global_allocator]
static GLOBAL: alloc_cap::Capped = alloc_cap::Capped::new();

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use serde_json::{json, Value};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use regen_core::decoder::{
    decode_parts_with_variant, decode_with_variant, operand_decorated, operand_str_ctx,
    render_base, render_sub,
};
use regen_core::resolver::routing_disqualified;
use regen_core::{
    conditional_modifier_holds, FieldAnchorGuard, LosslessFiGuard, Resolver,
};
use regen_sass::assembler::{Assembler, Control};
use regen_sass::parser::{parse_legacy, LInst, LNode};

use rayon::prelude::*;

// Visible to the crate so that the fuzz target, which compiles this file as a module, reaches
// `handle_request` (fuzz/fuzz_targets/handle_request.rs).
#[path = "sass/serve.rs"]
pub(crate) mod serve;
use serve::*;
#[path = "sass/template.rs"]
mod template;
use template::*;
#[path = "sass/tests.rs"]
#[cfg(test)]
mod tests;

#[derive(Parser, Debug)]
#[command(about = "Decode and assemble SASS offline")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Decode hex ICs (from args or stdin) to `<hex>\t<vk>\t<sass>`.
    Decode(DecodeArgs),
    /// Assemble SASS text lines to encoded 128-bit words.
    Assemble(AssembleArgs),
    /// Persistent JSONL server: load schema once, serve asm/dec requests.
    Serve(ServeArgs),
    /// One warmed engine per schema that forks a confined child for each engine a person needs
    /// (docs/ENGINE_TEMPLATE.md).
    #[cfg_attr(not(all(target_os = "linux", target_arch = "x86_64")), command(hide = true))]
    Template(TemplateArgs),
}

#[derive(clap::Args, Debug)]
struct DecodeArgs {
    schema: PathBuf,
    /// ICs as big-endian numeric hex (leading zeros / `0x` optional). Omit to
    /// read one per line from stdin.
    hex: Vec<String>,
    /// Render float immediates losslessly (`0f<hex>` field bits).
    #[arg(long)]
    lossless_fi: bool,
    /// Embed this modifier-order table into the schema (overwrites any
    /// `_modifier_order`), matching the Python tools' `load_modifier_order`.
    #[arg(long)]
    modifier_order: Option<PathBuf>,
}

#[derive(clap::Args, Debug)]
struct AssembleArgs {
    schema: PathBuf,
    /// One or more SASS text lines to assemble.
    text: Vec<String>,
    /// Scheduling stall cycles (control bits 105-108); default 1.
    #[arg(long)]
    stall: Option<u32>,
    /// Set the yield bit (control bit 109).
    #[arg(long = "yield")]
    yield_flag: bool,
    #[arg(long)]
    modifier_order: Option<PathBuf>,
}

#[derive(clap::Args, Debug)]
struct ServeArgs {
    #[arg(long)]
    schema: PathBuf,
    #[arg(long)]
    modifier_order: Option<PathBuf>,
}

/// Load a schema, optionally overwriting `_modifier_order` from a file.
fn load_schema(path: &Path, modifier_order: Option<&Path>) -> Result<Value> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let mut schema: Value =
        serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))?;
    regen_bin::targets::check_schema(&schema)?;
    if !schema.get("variants").is_some_and(Value::is_object) {
        anyhow::bail!("{} has no variants table, so it is not an instruction table", path.display());
    }
    if let Some(mo) = modifier_order {
        let ob = std::fs::read(mo).with_context(|| format!("read {}", mo.display()))?;
        let order: Value =
            serde_json::from_slice(&ob).with_context(|| format!("parse {}", mo.display()))?;
        schema
            .as_object_mut()
            .context("schema is not a JSON object")?
            .insert("_modifier_order".to_string(), order);
    }
    Ok(schema)
}

fn route<'a>(
    resolver: &'a Resolver,
    variants: &'a serde_json::Map<String, Value>,
    ic: u128,
) -> Option<(&'a str, &'a Value)> {
    resolver
        .find(ic)
        .and_then(|vk| variants.get(vk).map(|v| (vk, v)))
}

fn parse_hex_ic(tok: &str) -> Option<u128> {
    let t = tok.trim();
    let t = t
        .strip_prefix("0x")
        .or_else(|| t.strip_prefix("0X"))
        .unwrap_or(t);
    if t.is_empty() {
        return None;
    }
    u128::from_str_radix(t, 16).ok()
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Decode(a) => run_decode(a),
        Cmd::Assemble(a) => run_assemble(a),
        Cmd::Serve(a) => run_serve(a),
        Cmd::Template(a) => run_template(a),
    }
}

/// Words per ordered decode batch: decoded on the rayon pool and written in
/// input order, so stdin streams and memory stays bounded by one batch.
const DECODE_BATCH: usize = 8192;

fn run_decode(a: DecodeArgs) -> Result<()> {
    let schema = load_schema(&a.schema, a.modifier_order.as_deref())?;
    let variants = schema
        .get("variants")
        .and_then(|x| x.as_object())
        .context("schema has no variants")?;
    let order = schema.get("_modifier_order");
    let resolver = Resolver::build(&schema);
    let asm = Assembler::lazy(&schema);

    // A non-hex token, or a word no variant matches, keeps its line, marked
    // ERROR, so output stays aligned and the run exits 1. The lossless-FI guard
    // is thread-local, so install it here on the pool worker. A line may carry a
    // warning for stderr.
    let bad = std::sync::atomic::AtomicUsize::new(0);
    let line = |tok: &String| -> Option<(String, Option<String>)> {
        let t = tok.trim();
        if t.is_empty() {
            return None;
        }
        let Some(ic) = parse_hex_ic(t) else {
            bad.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // Escape control characters: a raw tab would add a TSV column.
            let shown: String = t
                .chars()
                .flat_map(|c| {
                    let esc: Vec<char> = if c.is_control() {
                        c.escape_default().collect()
                    } else {
                        vec![c]
                    };
                    esc
                })
                .collect();
            return Some((format!("{shown}\t\tERROR: not a 128-bit hex word"), None));
        };
        Some(match route(&resolver, variants, ic) {
            Some((vk, v)) => {
                let _g = a.lossless_fi.then(LosslessFiGuard::new);
                let text = decode_with_variant(v, ic, order);
                let warning = text_loss(&asm, ic, &text);
                (format!("{:x}\t{}\t{}", ic, vk, text), warning)
            }
            None => {
                bad.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                (format!("{:x}\t\tERROR: no instruction in this table matches the word", ic), None)
            }
        })
    };

    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    let emit = |out: &mut dyn Write, batch: &[String]| -> Result<()> {
        let lines: Vec<Option<(String, Option<String>)>> = batch.par_iter().map(line).collect();
        for (l, warning) in lines.into_iter().flatten() {
            writeln!(out, "{}", l)?;
            if let Some(w) = warning {
                eprintln!("{}", w);
            }
        }
        Ok(())
    };

    if a.hex.is_empty() {
        let stdin = std::io::stdin();
        let mut input = std::io::BufReader::with_capacity(256 * 1024, stdin.lock());
        let mut batch: Vec<String> = Vec::with_capacity(DECODE_BATCH);
        loop {
            let mut l = String::new();
            match input.read_line(&mut l) {
                Ok(0) => break,
                Ok(_) => batch.push(l),
                // Emit what was read before the broken line, then fail.
                Err(e) => {
                    emit(&mut out, &batch)?;
                    return Err(e.into());
                }
            }
            // Flush before another blocking read: a pipe producer may wait for output.
            let starved = !input.buffer().contains(&b'\n');
            if batch.len() == DECODE_BATCH || starved {
                emit(&mut out, &batch)?;
                batch.clear();
                if starved {
                    out.flush()?;
                }
            }
        }
    } else {
        for batch in a.hex.chunks(DECODE_BATCH) {
            emit(&mut out, batch)?;
        }
    }
    out.flush()?;
    let bad = bad.into_inner();
    if bad > 0 {
        anyhow::bail!("{bad} input line(s) could not be decoded (marked ERROR above)");
    }
    Ok(())
}

/// A warning when the decoded text, assembled with the word's own control and
/// reuse bits, does not give the word back. nvdisasm's text leaves some fields
/// out (the sm_80 and sm_89 memory descriptor, NaN payloads and a few others),
/// so assembling the text writes defaults there.
fn text_loss(asm: &Assembler, ic: u128, text: &str) -> Option<String> {
    let field = |start: u32, len: u32| ((ic >> start) & ((1u128 << len) - 1)) as u32;
    let control = Control {
        stall: field(105, 4),
        yield_: field(109, 1),
        wr_barrier: field(110, 3),
        rd_barrier: field(113, 3),
        wait_mask: field(116, 6),
    };
    // A control word the assembler refuses is compared outside bits 105-121 only.
    let (control, mask) = match control.validate() {
        Ok(()) => (control, u128::MAX),
        Err(_) => (Control::default(), !(((1u128 << 17) - 1) << 105)),
    };
    let rebuilt = match asm.assemble(text, Some(control), Some(field(122, 4))) {
        Ok(r) => r.ic,
        Err(e) => {
            let why = e.msg.lines().next().unwrap_or("");
            return Some(format!("warning: {ic:x}: the text does not assemble again ({why})"));
        }
    };
    let diff = (rebuilt ^ ic) & mask;
    if diff == 0 {
        return None;
    }
    let mut ranges: Vec<String> = Vec::new();
    let mut bit = 0;
    while bit < 128 {
        if diff >> bit & 1 == 0 {
            bit += 1;
            continue;
        }
        let start = bit;
        while bit < 128 && diff >> bit & 1 == 1 {
            bit += 1;
        }
        ranges.push(if bit - start == 1 { start.to_string() } else { format!("{}-{}", start, bit - 1) });
    }
    Some(format!(
        "warning: {ic:x}: the text does not show bit(s) {}, so assembling it with these control bits gives {rebuilt:032x}",
        ranges.join(", ")
    ))
}

fn run_assemble(a: AssembleArgs) -> Result<()> {
    let schema = load_schema(&a.schema, a.modifier_order.as_deref())?;
    // Only the variants these lines try build their tables (8 to 10 s and 1 GB for all of a
    // CUDA 13.5 schema's).
    let asm = Assembler::lazy(&schema);
    let mut ctl = Control::default();
    if let Some(s) = a.stall {
        ctl.stall = s;
    }
    if a.yield_flag {
        ctl.yield_ = 1;
    }
    let control = if a.stall.is_some() || a.yield_flag {
        Some(ctl)
    } else {
        None
    };

    let mut rc = 0;
    for line in &a.text {
        match asm.assemble(line, control, None) {
            Ok(r) => println!("{:032x}  {:<32}  {}", r.ic, r.vk, r.sass),
            Err(e) => {
                rc = 1;
                println!("FAIL: {}", e.msg);
                for why in e.reasons.iter().take(24) {
                    println!("   - {}", why);
                }
            }
        }
    }
    // SASS_ASM_STATS=1: candidate economics on stderr.
    if let Some(s) = regen_sass::assembler::asm_stats_dump() {
        eprint!("{}", s);
    }
    std::process::exit(rc);
}

