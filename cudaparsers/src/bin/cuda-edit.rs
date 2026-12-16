// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! `cuda-edit` — decompose a CUDA-bearing artifact into an editable directory,
//! then regenerate it from your edits, rewriting only what changed.
//! `cuda-edit --help` prints the verbs ([`USAGE`]); see `EDITING.md` for the
//! editing model and the layer-1 limits.

use std::path::Path;
use std::process::ExitCode;

use cuda_parsers::cubin::Cubin;
use cuda_parsers::dwarf_line::{self, LineMap};
use cuda_parsers::json::json_string;
use cuda_parsers::param;
use cuda_parsers::toolchain::{self, ApplyOptions, InputKind};

/// The verbs, as `--help` and a usage error print them.
const USAGE: &str = "usage:
  cuda-edit dump  <host-binary|cubin|fatbin> <dir> [--no-disasm]
  cuda-edit list  <dir> [--json]
  cuda-edit apply <dir> <out> [--assembler '<cmd>'] [--force]
  cuda-edit line-map <in.cubin> <out.cubin> --map <line_map.json> [--inline-markers keep|drop|auto]
  cuda-edit param-append <in.cubin> <kernel> <out.cubin>
  cuda-edit regcount <in.cubin> <kernel> <count> <out.cubin> [--allow-shrink]
  cuda-edit frame-grow <in.cubin> <kernel> <bytes> <out.cubin>
  cuda-edit patch-words <in.cubin> <kernel> <out.cubin> <patches.txt>
  cuda-edit cluster-dims <in.cubin> <kernel> <x> <y> <z> <out.cubin>
  cuda-edit compose <spec.json> <out.cubin>
  cuda-edit nvinfo-layouts";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let r = match args.get(1).map(String::as_str) {
        Some("dump") => cmd_dump(&args[2..]),
        Some("list") => cmd_list(&args[2..]),
        Some("apply") => cmd_apply(&args[2..]),
        Some("line-map") => cmd_line_map(&args[2..]),
        Some("param-append") => cmd_param_append(&args[2..]),
        Some("regcount") => cmd_regcount(&args[2..]),
        Some("frame-grow") => cmd_frame_grow(&args[2..]),
        Some("patch-words") => cmd_patch_words(&args[2..]),
        Some("cluster-dims") => cmd_cluster_dims(&args[2..]),
        Some("compose") => cmd_compose(&args[2..]),
        Some("nvinfo-layouts") => cmd_nvinfo_layouts(&args[2..]),
        Some("--version" | "-V") => {
            println!("cuda-edit {}", env!("CARGO_PKG_VERSION"));
            return ExitCode::SUCCESS;
        }
        Some("help" | "-h" | "--help") => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::FAILURE;
        }
    };
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Split CLI args into validated `--*` flags and positional args, honoring `--` and per-verb `-h`/`--help`.
/// Returns `Ok(None)` when help was printed.
fn split_flags_and_pos<'a>(
    a: &'a [String],
    synopsis: &str,
    known_flags: &[&str],
) -> std::io::Result<Option<(Vec<&'a str>, Vec<&'a str>)>> {
    let mut flags = Vec::new();
    let mut pos = Vec::new();
    let mut after_sep = false;
    for s in a {
        let s = s.as_str();
        if !after_sep {
            if s == "--" {
                after_sep = true;
                continue;
            }
            if s == "-h" || s == "--help" {
                println!("usage: cuda-edit {synopsis}");
                return Ok(None);
            }
            if s.starts_with("--") {
                if !known_flags.contains(&s) {
                    return Err(usage(&format!("unexpected argument `{s}`")));
                }
                flags.push(s);
                continue;
            }
        }
        pos.push(s);
    }
    Ok(Some((flags, pos)))
}

fn cmd_patch_words(a: &[String]) -> std::io::Result<()> {
    let synopsis = "patch-words <in.cubin> <kernel> <out.cubin> <patches.txt>";
    let Some((_, pos)) = split_flags_and_pos(a, synopsis, &[])? else {
        return Ok(());
    };
    let [input, kernel, out, patches_path] = pos.as_slice() else {
        return Err(usage(synopsis));
    };
    let patches = cuda_parsers::patch::parse_words(&std::fs::read_to_string(patches_path)?)?;
    let mut data = std::fs::read(input)?;
    let original = data.clone();
    cuda_parsers::patch::patch_words(&mut data, kernel, &patches)?;
    // No changed control word on a suspended arch (src/suspended.rs)
    cuda_parsers::suspended::check_cubin(&original, &data)?;
    write_atomic(Path::new(out), &data)
}

/// The .nv.info rules a rewrite follows, one line each: `strided <attr> <stride> <word>` for a table
/// of code offsets, `branch-targets <attr>` for the jump tables, `no-code-offset <fmt> <attr>` for a
/// record of that format and attribute known to hold none, and `refuses-move <fmt> <attr>` for a
/// record under which code may not move (nvinfo::refuses_move, which combines the others and which
/// nvinfo::code_move_refusal applies to each record). rsi_core.nvinfo_tables mirrors them, and its
/// tests compare the two for every format and attribute.
fn cmd_nvinfo_layouts(a: &[String]) -> std::io::Result<()> {
    use cuda_parsers::nvinfo::{self, EiFmt, OffsetLayout};
    let Some((_, pos)) = split_flags_and_pos(a, "nvinfo-layouts", &[])? else {
        return Ok(());
    };
    if let Some(s) = pos.first() {
        return Err(usage(&format!("unexpected argument `{s}`")));
    }
    for a in 0..=u8::MAX {
        match nvinfo::offset_layout(a) {
            OffsetLayout::Strided { stride, word } => println!("strided {a:#04x} {stride} {word}"),
            OffsetLayout::IndirectBranchTargets => println!("branch-targets {a:#04x}"),
            OffsetLayout::None => {}
        }
        for fmt in [EiFmt::Nval, EiFmt::Bval, EiFmt::Hval, EiFmt::Sval] {
            if nvinfo::holds_no_code_offset(fmt, a) {
                println!("no-code-offset {} {a:#04x}", fmt as u8);
            }
            if nvinfo::refuses_move(fmt, a) {
                println!("refuses-move {} {a:#04x}", fmt as u8);
            }
        }
    }
    Ok(())
}

/// Append EXPLICIT_CLUSTER/CTA_PER_CLUSTER to nv.info and Mercury; move only
/// those section bodies to EOF. Emit cluster-dims@1; refusal writes nothing
/// and prefixes its code (cluster_conflict, bad_cluster, ...).
fn cmd_cluster_dims(a: &[String]) -> std::io::Result<()> {
    let synopsis = "cluster-dims <in.cubin> <kernel> <x> <y> <z> <out.cubin>";
    let Some((_, pos)) = split_flags_and_pos(a, synopsis, &[])? else {
        return Ok(());
    };
    if pos.len() != 6 {
        return Err(usage(synopsis));
    }
    let mut dims = [0u32; 3];
    for (d, s) in dims.iter_mut().zip(&pos[2..5]) {
        *d = s
            .parse()
            .map_err(|_| usage(&format!("cluster dims must be whole numbers, not `{s}`")))?;
    }
    let bytes = read_raw_cubin(pos[0], "cluster-dims")?;
    let edit = cuda_parsers::cluster::set_cluster_dims(&bytes, pos[1], dims)?;
    let warnings = Cubin::parse(&edit.bytes)?.introduced_diagnostics(&bytes)?;
    if !warnings.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "cluster-dims: the edited cubin failed validate(): {}",
                warnings.join("; ")
            ),
        ));
    }
    write_atomic(Path::new(pos[5]), &edit.bytes)?;
    println!("{}", edit.to_json());
    Ok(())
}

/// Write a one-kernel cubin from a `cuda-edit/compose@1` spec: the shell kernel with its text
/// replaced and every piece's metadata moved in (EDITING.md section 6e). Prints a `compose@1`
/// line; a refusal writes nothing.
fn cmd_compose(a: &[String]) -> std::io::Result<()> {
    let synopsis = "compose <spec.json> <out.cubin>";
    let Some((_, pos)) = split_flags_and_pos(a, synopsis, &[])? else {
        return Ok(());
    };
    let [spec_path, out] = pos.as_slice() else {
        return Err(usage(synopsis));
    };
    let text = std::fs::read_to_string(spec_path)
        .map_err(|e| std::io::Error::new(e.kind(), format!("reading {spec_path}: {e}")))?;
    let base = Path::new(spec_path).parent().unwrap_or(Path::new("."));
    let spec = cuda_parsers::compose::Spec::parse_json(&text, base)?;
    let composed = cuda_parsers::compose::compose(&spec)?;
    if cuda_parsers::suspended::cubin_sm(&composed.bytes)
        .is_some_and(|s| cuda_parsers::suspended::SUSPENDED_SMS.contains(&s))
    {
        let shell_bytes = std::fs::read(&spec.shell)?;
        cuda_parsers::suspended::check_cubin(&shell_bytes, &composed.bytes)?;
    }
    write_atomic(Path::new(out), &composed.bytes)?;
    println!("{}", composed.report.to_json());
    Ok(())
}

fn cmd_dump(a: &[String]) -> std::io::Result<()> {
    let synopsis = "dump <host-binary|cubin|fatbin> <dir> [--no-disasm]";
    let Some((flags, pos)) = split_flags_and_pos(a, synopsis, &["--no-disasm"])? else {
        return Ok(());
    };
    let no_disasm = flags.contains(&"--no-disasm");
    let [input, dir] = pos.as_slice() else {
        return Err(usage("dump <input> <dir> [--no-disasm]"));
    };
    let dump = if no_disasm {
        toolchain::dump_without_disasm
    } else {
        toolchain::dump
    };
    let m = dump(Path::new(input), Path::new(dir))?;
    let kernels: usize = m.cubins.iter().map(|c| c.kernels.len()).sum();
    println!(
        "dumped {} ({} cubin(s), {} kernel(s)) -> {}",
        input,
        m.cubins.len(),
        kernels,
        dir
    );
    for c in &m.cubins {
        println!(
            "  {}: sm_{} {} bytes, slot {}, {}{} — kernels: {}",
            c.dir,
            c.sm,
            c.cubin_len,
            if c.slot_size == u64::MAX {
                "whole-file".into()
            } else {
                c.slot_size.to_string()
            },
            c.compression.as_str(),
            if c.kernels.is_empty() { " (stub)" } else { "" },
            c.kernels
                .iter()
                .map(|k| k.name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    Ok(())
}

fn cmd_list(a: &[String]) -> std::io::Result<()> {
    let synopsis = "list <dir> [--json]";
    let Some((flags, pos)) = split_flags_and_pos(a, synopsis, &["--json"])? else {
        return Ok(());
    };
    let json = flags.contains(&"--json");
    let [dir] = pos.as_slice() else {
        if pos.len() > 1 {
            return Err(usage(&format!("unexpected argument `{}`", pos[1])));
        }
        return Err(usage(synopsis));
    };
    let manifest = toolchain::load_manifest(Path::new(dir))?;
    if json {
        print!("{}", manifest.editable_kernels_json());
        return Ok(());
    }
    println!("cubin\tsm\tkernel\tbin");
    for k in manifest.editable_kernels() {
        println!("{}\tsm_{}\t{}\t{}", k.cubin_dir, k.sm, k.kernel_name, k.bin);
    }
    Ok(())
}

fn cmd_apply(a: &[String]) -> std::io::Result<()> {
    let synopsis = "apply <dir> <out> [--assembler '<cmd>'] [--force]";
    let mut dir = None;
    let mut out = None;
    let mut opts = ApplyOptions::default();
    let mut after_sep = false;
    let mut i = 0;
    while i < a.len() {
        let s = a[i].as_str();
        if !after_sep {
            match s {
                "--" => {
                    after_sep = true;
                    i += 1;
                    continue;
                }
                "-h" | "--help" => {
                    println!("usage: cuda-edit {synopsis}");
                    return Ok(());
                }
                "--assembler" => {
                    i += 1;
                    opts.assembler_cmd = Some(
                        a.get(i)
                            .cloned()
                            .ok_or_else(|| usage("apply <dir> <out> --assembler <cmd>"))?,
                    );
                    i += 1;
                    continue;
                }
                "--force" => {
                    opts.force = true;
                    i += 1;
                    continue;
                }
                f if f.starts_with("--") => {
                    return Err(usage(&format!("unexpected argument `{f}`")));
                }
                _ => {}
            }
        }
        if dir.is_none() {
            dir = Some(s.to_string());
        } else if out.is_none() {
            out = Some(s.to_string());
        } else {
            return Err(usage(&format!("unexpected argument `{s}`")));
        }
        i += 1;
    }
    let (dir, out) = (
        dir.ok_or_else(|| usage("apply <dir> <out>"))?,
        out.ok_or_else(|| usage("apply <dir> <out>"))?,
    );
    let report = toolchain::apply(Path::new(&dir), Path::new(&out), &opts)?;
    if report.changed_kernels.is_empty() && report.changed_cubins.is_empty() {
        println!("no changes detected; wrote byte-identical {out}");
    } else {
        let cubins = if report.changed_cubins.is_empty() {
            "-".to_string()
        } else {
            report.changed_cubins.join(", ")
        };
        let kernels = if report.changed_kernels.is_empty() {
            "-".to_string()
        } else {
            report.changed_kernels.join(", ")
        };
        println!(
            "rewrote {} cubin(s) ({} grown), changed cubins: {}; changed kernels: {} -> {} ({} bytes)",
            report.rewritten_cubins,
            report.grown_cubins,
            cubins,
            kernels,
            out,
            report.bytes_written
        );
    }
    // one line per kernel whose .map copied jump tables (TOOLCHAIN.md)
    for t in &report.table_copies {
        println!("jtcopy@1 {}", t.to_json());
    }
    Ok(())
}

/// Rewrite a raw cubin's DWARF line tables from a `cuda-edit/line-map@1`
/// JSON document. Use it after an edit that moved or resized a kernel's
/// code, so `.debug_line` / `.nv_debug_line_sass` describe the new layout.
fn cmd_line_map(a: &[String]) -> std::io::Result<()> {
    let synopsis =
        "line-map <in.cubin> <out.cubin> --map <line_map.json> [--inline-markers keep|drop|auto]";
    let mut input = None;
    let mut out = None;
    let mut map_path = None;
    let mut markers = "auto".to_string();
    let mut after_sep = false;
    let mut i = 0;
    while i < a.len() {
        let s = a[i].as_str();
        if !after_sep {
            match s {
                "--" => {
                    after_sep = true;
                    i += 1;
                    continue;
                }
                "-h" | "--help" => {
                    println!("usage: cuda-edit {synopsis}");
                    return Ok(());
                }
                "--map" => {
                    i += 1;
                    map_path = Some(
                        a.get(i)
                            .cloned()
                            .ok_or_else(|| usage("line-map <in.cubin> <out.cubin> --map <json>"))?,
                    );
                    i += 1;
                    continue;
                }
                "--inline-markers" => {
                    i += 1;
                    markers = a
                        .get(i)
                        .cloned()
                        .ok_or_else(|| usage("--inline-markers keep|drop|auto"))?;
                    if !matches!(markers.as_str(), "keep" | "drop" | "auto") {
                        return Err(usage("--inline-markers keep|drop|auto"));
                    }
                    i += 1;
                    continue;
                }
                f if f.starts_with("--") => {
                    return Err(usage(&format!("unexpected argument `{f}`")));
                }
                _ => {}
            }
        }
        if input.is_none() {
            input = Some(s.to_string());
        } else if out.is_none() {
            out = Some(s.to_string());
        } else {
            return Err(usage(&format!("unexpected argument `{s}`")));
        }
        i += 1;
    }
    let (input, out, map_path) = match (input, out, map_path) {
        (Some(a), Some(b), Some(c)) => (a, b, c),
        _ => {
            return Err(usage(
                "line-map <in.cubin> <out.cubin> --map <line_map.json>",
            ))
        }
    };
    let bytes = read_raw_cubin(&input, "line-map")?;
    let map = LineMap::parse_json(&std::fs::read_to_string(&map_path)?)?;
    let mut cb = Cubin::parse(&bytes)?;
    let mode = match markers.as_str() {
        "drop" => dwarf_line::InlineMarkers::Drop,
        _ => dwarf_line::InlineMarkers::Keep,
    };
    // Under auto, markers the rewrite cannot point strictly backwards degrade to drop by name,
    // without a probe: such a stream can melt nvdisasm -gi. keep refuses.
    let mut refused = None;
    let mut report = match dwarf_line::apply_line_map_with(&mut cb, &map, mode) {
        Ok(r) => r,
        Err(e) if markers == "auto" && dwarf_line::is_inline_ctx_refusal(&e) => {
            refused = Some(e.to_string());
            dwarf_line::RewriteReport::default()
        }
        Err(e) => return Err(e),
    };
    if markers == "auto" {
        let drop_rewrite = |report: &mut dwarf_line::RewriteReport,
                            cb: &mut Cubin,
                            why: &str|
         -> std::io::Result<()> {
            let mut fresh = Cubin::parse(&bytes)?;
            *report =
                dwarf_line::apply_line_map_with(&mut fresh, &map, dwarf_line::InlineMarkers::Drop)?;
            report.notes.push(format!(
                "inline markers dropped: {why}; rows keep their file and line"
            ));
            *cb = fresh;
            println!("line-map {}: inline-markers=dropped ({why})", map.kernel);
            Ok(())
        };
        if let Some(why) = refused {
            drop_rewrite(&mut report, &mut cb, &why)?;
        } else if let Some(why) = auto_marker_policy(&bytes, &cb, &report, Path::new(&out), |c| {
            let mut fresh = Cubin::parse(&bytes)?;
            dwarf_line::apply_line_map_with(&mut fresh, &map, dwarf_line::InlineMarkers::Drop)?;
            std::fs::write(c, fresh.try_to_bytes()?)
        }) {
            drop_rewrite(&mut report, &mut cb, &why)?;
        }
    }
    write_atomic(Path::new(&out), &cb.try_to_bytes()?)?;
    for n in &report.notes {
        eprintln!("cuda-edit: note: {n}");
    }
    for s in &report.sections {
        println!(
            "line-map {}: {} rows={} copied={} new={} markers={} end={:#x}",
            map.kernel, s.section, s.rows_out, s.copied, s.synthesized, s.markers_out, s.end
        );
    }
    Ok(())
}

/// Raw-cubin verbs: <input> ARGS.. <output>, flags anywhere. Read/parse, edit
/// with arity arguments, reject introduced validate() diagnostics (as apply does),
/// and write atomically. Refusal writes nothing.
fn edit_raw_cubin<T>(
    a: &[String],
    verb: &str,
    synopsis: &str,
    arity: usize,
    known_flags: &[&str],
    edit: impl FnOnce(&mut Cubin, &[&str], &[&str]) -> std::io::Result<T>,
) -> std::io::Result<Option<T>> {
    let Some((flags, pos)) = split_flags_and_pos(a, synopsis, known_flags)? else {
        return Ok(None);
    };
    if pos.len() != arity + 2 {
        return Err(usage(synopsis));
    }
    let bytes = read_raw_cubin(pos[0], verb)?;
    let mut cb = Cubin::parse(&bytes)?;
    let r = edit(&mut cb, &pos[1..=arity], &flags)?;
    let warnings = cb.introduced_diagnostics(&bytes)?;
    if !warnings.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "{verb}: the edited cubin failed validate(): {}",
                warnings.join("; ")
            ),
        ));
    }
    write_atomic(Path::new(pos[arity + 1]), &cb.try_to_bytes()?)?;
    Ok(Some(r))
}

/// Append one trailing 8-byte pointer parameter to a kernel's metadata, so a
/// patched kernel can be launched with one extra buffer pointer. Prints the new
/// parameter's constant-bank offset as a `param-append@1` line.
fn cmd_param_append(a: &[String]) -> std::io::Result<()> {
    let synopsis = "param-append <in.cubin> <kernel> <out.cubin>";
    let Some((added, merc)) = edit_raw_cubin(a, "param-append", synopsis, 1, &[], |cb, args, _| {
        let merc = format!(".nv.merc.nv.info.{}", args[0]);
        Ok((
            param::append_pointer_param(cb, args[0])?,
            cb.elf.find_section(&merc).is_some(),
        ))
    })?
    else {
        return Ok(());
    };
    if !added.mercury_updated && merc {
        eprintln!(
            "cuda-edit: note: the Mercury copy .nv.merc.nv.info.{} does not mirror this \
kernel's parameters, so it was left unchanged (it is not what executes on the matching arch)",
            added.kernel
        );
    }
    println!("{}", added.to_json());
    Ok(())
}

/// Set a kernel's declared register count — the count the driver allocates
/// at launch. Prints the new and the old count as a `regcount@1` line. A count
/// below the current one refuses unless `--allow-shrink` is given.
fn cmd_regcount(a: &[String]) -> std::io::Result<()> {
    let synopsis = "regcount <in.cubin> <kernel> <count> <out.cubin> [--allow-shrink]";
    let Some((kernel, count, was)) = edit_raw_cubin(
        a,
        "regcount",
        synopsis,
        2,
        &["--allow-shrink"],
        |cb, args, flags| {
            let (kernel, count) = (args[0], args[1]);
            let count: u32 = count
                .parse()
                .map_err(|_| usage(&format!("count must be a whole number, not `{count}`")))?;
            let was = cb.set_regcount_with(kernel, count, flags.contains(&"--allow-shrink"))?;
            Ok((kernel.to_string(), count, was))
        },
    )?
    else {
        return Ok(());
    };
    println!(
        "regcount@1 {{\"kernel\": {}, \"regcount\": {count}, \"was\": {was}}}",
        json_string(&kernel)
    );
    Ok(())
}

/// Grow a kernel's stack frame (`EIATTR_FRAME_SIZE`) and its declared stack
/// (`EIATTR_MIN_STACK_SIZE`) by `bytes`, a multiple of 16: the driver backs
/// that much more local memory per thread; a max stack record below the new
/// stack rises to it. Prints the new and the old frame, stack and max stack
/// as a `frame-grow@1` line. A kernel with no frame or no stack record
/// refuses.
fn cmd_frame_grow(a: &[String]) -> std::io::Result<()> {
    let synopsis = "frame-grow <in.cubin> <kernel> <bytes> <out.cubin>";
    let Some((kernel, g)) = edit_raw_cubin(a, "frame-grow", synopsis, 2, &[], |cb, args, _| {
        let (kernel, by) = (args[0], args[1]);
        let by: u32 = by
            .parse()
            .map_err(|_| usage(&format!("bytes must be a whole number, not `{by}`")))?;
        Ok((kernel.to_string(), cb.grow_frame_size(kernel, by)?))
    })?
    else {
        return Ok(());
    };
    let opt = |v: Option<u32>| v.map_or("null".to_string(), |v| v.to_string());
    println!(
        "frame-grow@1 {{\"kernel\": {}, \"frame_size\": {}, \"was\": {}, \
\"min_stack_size\": {}, \"min_stack_was\": {}, \"max_stack_size\": {}, \
\"max_stack_was\": {}}}",
        json_string(&kernel),
        g.frame_size,
        g.was,
        g.min_stack_size,
        g.min_stack_was,
        opt(g.max_stack_size),
        opt(g.max_stack_was)
    );
    Ok(())
}

/// Read a file that must be a raw cubin (not a fatbin or a host binary).
fn read_raw_cubin(path: &str, verb: &str) -> std::io::Result<Vec<u8>> {
    let bytes = std::fs::read(path)?;
    match toolchain::detect_kind(&bytes) {
        Some(InputKind::Cubin) => Ok(bytes),
        Some(k) => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "{verb} operates on a raw cubin; `{path}` is a {}",
                k.as_str()
            ),
        )),
        None => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("`{path}` is not a CUDA binary"),
        )),
    }
}

/// Capped nvdisasm probe. CUDA 13.4 -c -gi on a rewritten 1336-instruction
/// marker stream used 41.8s/15.2GB versus 0.5s/69MB before rewriting, despite
/// matching structural checks. Probe above a marker floor with address-space
/// and time limits. Missing nvdisasm/timeout keeps markers; bounded serve
/// disassembly remains the backstop.
enum Probe {
    Pass,
    Fail,
    Signal,
    Unavailable,
}

/// One capped nvdisasm -c -gi over `path`. 1 GiB / 15 s: a healthy -gi
/// peaks under 100 MB in ~0.4 s; the melt grows ~0.35 GB/s, so it dies in
/// ~3 s instead of wedging anything. The shell execs timeout, which leads its
/// own process group with nvdisasm in it. A probe still running 5 s after
/// timeout's TERM (an nvdisasm that ignores it) is KILLed here with its whole
/// group, a failure as the TERM is; and once the probe exits, anything left in
/// its group is KILLed while its pid is still unreaped and so still ours, so no
/// nvdisasm outlives the probe. Linux adopts and reaps its orphaned descendants
/// before returning, because sending KILL alone does not wait for their exit.
/// Without /proc it is waited for as it ends.
fn capped_gi_probe(nvdisasm: &str, path: &Path) -> Probe {
    if !prepare_probe_reaping() {
        return Probe::Unavailable;
    }
    let child = std::process::Command::new("sh")
        .arg("-c")
        .arg("ulimit -v 1048576; exec timeout 15 \"$0\" -c -gi \"$1\" > /dev/null 2>&1")
        .arg(nvdisasm)
        .arg(path)
        .spawn();
    let mut child = match child {
        Ok(c) => c,
        Err(_) => return Probe::Unavailable,
    };
    let pid = child.id();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    let mut capped = false;
    loop {
        match proc_state(pid) {
            Some(b'Z') => {
                kill_probe_group(pid);
                break;
            }
            Some(_) => {}
            None => break,
        }
        if std::time::Instant::now() >= deadline {
            kill_probe_group(pid);
            capped = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let status = child.wait();
    reap_probe_descendants(pid);
    if capped {
        return Probe::Fail;
    }
    match status {
        Ok(s) if s.success() => Probe::Pass,
        // 126/127 = probe machinery missing. A SIGNAL (code None) is a kill:
        // from outside (a watchdog under box pressure), or nvdisasm's own crash
        // signal, which timeout re-raises. Everything else: the capped nvdisasm
        // died on its own.
        Ok(s) => match s.code() {
            Some(126) | Some(127) => Probe::Unavailable,
            Some(_) => Probe::Fail,
            None => Probe::Signal,
        },
        Err(_) => Probe::Unavailable,
    }
}

/// A process's state letter from /proc (b'Z' for an unreaped zombie), or None
/// when it cannot be read.
#[cfg(target_os = "linux")]
fn proc_state(pid: u32) -> Option<u8> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    stat.rsplit_once(')')?.1.trim_start().bytes().next()
}

#[cfg(not(target_os = "linux"))]
fn proc_state(_pid: u32) -> Option<u8> {
    None
}

/// An ignored SIGCHLD, inherited from whoever started cuda-edit, has the kernel
/// reap the probe unasked: its pid is then free for reuse before the group kill,
/// and its exit status is lost (a melt read as no probe at all).
/// The subreaper also owns nvdisasm when timeout dies, so cleanup can wait for
/// that descendant instead of leaving its termination to another process.
#[cfg(target_os = "linux")]
fn prepare_probe_reaping() -> bool {
    use std::os::raw::c_ulong;
    extern "C" {
        fn signal(signum: i32, handler: usize) -> usize;
        fn prctl(option: i32, ...) -> i32;
    }
    const SIGCHLD: i32 = 17;
    const SIG_DFL: usize = 0;
    const PR_SET_CHILD_SUBREAPER: i32 = 36;
    // SAFETY: both operations change only this CLI process's child handling;
    // signal installs no handler, and prctl takes only integer arguments here.
    unsafe {
        signal(SIGCHLD, SIG_DFL) != usize::MAX
            && prctl(
                PR_SET_CHILD_SUBREAPER,
                1 as c_ulong,
                0 as c_ulong,
                0 as c_ulong,
                0 as c_ulong,
            ) == 0
    }
}

#[cfg(not(target_os = "linux"))]
fn prepare_probe_reaping() -> bool {
    true
}

#[cfg(target_os = "linux")]
fn reap_probe_descendants(pid: u32) {
    extern "C" {
        fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
    }
    loop {
        let mut status = 0;
        // SAFETY: only children in this probe's process group are waited for.
        // The group was killed while its leader was still ours and unreaped.
        let waited = unsafe { waitpid(-(pid as i32), &mut status, 0) };
        if waited > 0 {
            continue;
        }
        if waited < 0 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted {
            continue;
        }
        break;
    }
}

#[cfg(not(target_os = "linux"))]
fn reap_probe_descendants(_pid: u32) {}

/// KILL a probe's process group and the probe itself; called only while the
/// probe is unreaped, so the group id cannot be another process's.
fn kill_probe_group(pid: u32) {
    let _ = std::process::Command::new("sh")
        .arg("-c")
        .arg("kill -9 -\"$0\" \"$0\" 2>/dev/null")
        .arg(pid.to_string())
        .status();
}

/// --inline-markers auto: Some(reason) drops markers only when the keep probe
/// fails and a staged drop variant disassembles. Failure on both belongs to the
/// cubin/tool and must not cache a melt or silently remove annotations.
fn auto_marker_policy(
    input_bytes: &[u8],
    kept: &Cubin,
    report: &cuda_parsers::dwarf_line::RewriteReport,
    out: &Path,
    write_drop_variant: impl Fn(&Path) -> std::io::Result<()>,
) -> Option<String> {
    // Probe only marker-heavy tables (the observed pathology needs scale).
    // CUDA_EDIT_LINEMAP_PROBE_MIN overrides the floor — tests set it to 1
    // to reach the degrade path with a small fixture.
    let probe_min = std::env::var("CUDA_EDIT_LINEMAP_PROBE_MIN")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(32);
    let markers: usize = report.sections.iter().map(|s| s.markers_out).sum();
    if markers < probe_min {
        return None;
    }
    let dir = match out.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => std::path::PathBuf::from("."),
    };
    let nvdisasm = std::env::var("NVDISASM")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "nvdisasm".to_string());
    // Key the verdict on rewritten line-program bytes, not base/map marker count.
    // Identical reapplication hits; changed tables require a fresh probe.
    let key = probe_cache_key(input_bytes, &line_program_bytes(kept), markers, &nvdisasm);
    // Persist verdicts outside apply tempdirs. Content keys share safely; tmp+rename
    // races can cost a re-probe but cannot install a partial verdict.
    let cache = std::env::var("CUDA_EDIT_CACHE_DIR")
        .map(std::path::PathBuf::from)
        .ok()
        .or_else(|| {
            std::env::var("XDG_CACHE_HOME")
                .map(|h| std::path::PathBuf::from(h).join("cuda-edit"))
                .ok()
        })
        .or_else(|| {
            std::env::var("HOME")
                .map(|h| std::path::PathBuf::from(h).join(".cache/cuda-edit"))
                .ok()
        })
        .unwrap_or_else(|| dir.clone());
    let _ = std::fs::create_dir_all(&cache);
    let cache = cache.join("linemap-probe-verdicts");
    if let Some(hit) = probe_cache_get(&cache, &key) {
        return if hit {
            Some(format!(
                "cached melt verdict for this base table ({markers} markers)"
            ))
        } else {
            None
        };
    }
    let tmp = dir.join(format!(".linemap-probe.{}.cubin", unique_tmp_tag()));
    let Ok(kept_bytes) = kept.try_to_bytes() else {
        return None; // cannot stage the probe: keep markers
    };
    if std::fs::write(&tmp, kept_bytes).is_err() {
        let _ = std::fs::remove_file(&tmp);
        return None; // cannot stage the probe: keep markers
    }
    let kept_probe = capped_gi_probe(&nvdisasm, &tmp);
    let _ = std::fs::remove_file(&tmp);
    match kept_probe {
        Probe::Pass => {
            probe_cache_put(&cache, &key, false);
            None
        }
        Probe::Unavailable => None,
        Probe::Signal => Some(format!(
            "capped nvdisasm -gi was killed from outside on the rewritten \
table ({markers} markers; not cached)"
        )),
        Probe::Fail => {
            // Counter-probe: markers dropped, same rows. Only a pass here
            // proves the melt was the markers'. Note: tests match `*probe-drop*`.
            let tmp2 = dir.join(format!(".linemap-probe-drop.{}.cubin", unique_tmp_tag()));
            let counter = match write_drop_variant(&tmp2) {
                Ok(()) => capped_gi_probe(&nvdisasm, &tmp2),
                Err(_) => Probe::Unavailable,
            };
            let _ = std::fs::remove_file(&tmp2);
            match counter {
                Probe::Pass => {
                    probe_cache_put(&cache, &key, true);
                    Some(format!(
                        "capped nvdisasm -gi melted on the rewritten table \
({markers} markers) and passed with them dropped"
                    ))
                }
                // Both fail: not marker pathology. Keep the markers and
                // cache nothing — the serve's bounded guard names it.
                _ => {
                    eprintln!(
                        "cuda-edit: note: capped nvdisasm -gi failed with AND \
without markers — keeping markers; not a marker melt"
                    );
                    None
                }
            }
        }
    }
}

/// The line sections a `-gi` probe reads.
const PROBE_LINE_SECTIONS: [&str; 2] = [".debug_line", ".nv_debug_line_sass"];

/// The line-program bytes of the cubin the probe runs on.
fn line_program_bytes(cb: &Cubin) -> Vec<u8> {
    let mut out = Vec::new();
    for name in PROBE_LINE_SECTIONS {
        if let Some(i) = cb.elf.find_section(name) {
            out.extend_from_slice(&cb.elf.sections[i].data);
        }
    }
    out
}

/// Unique suffix per temp file within a process (`<pid>.<seq>`).
fn unique_tmp_tag() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{}.{seq}", std::process::id())
}

/// Deterministic FNV-1a 64-bit hasher for persistent on-disk cache keys.
struct Fnv64(u64);

impl Fnv64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    fn new() -> Self {
        Self(Self::OFFSET)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    fn write_u8(&mut self, v: u8) {
        self.write(&[v]);
    }

    fn write_u32(&mut self, v: u32) {
        self.write(&v.to_le_bytes());
    }

    fn write_u64(&mut self, v: u64) {
        self.write(&v.to_le_bytes());
    }

    fn write_u128(&mut self, v: u128) {
        self.write(&v.to_le_bytes());
    }

    fn write_len_prefixed(&mut self, bytes: &[u8]) {
        self.write_u64(bytes.len() as u64);
        self.write(bytes);
    }

    fn finish(self) -> u64 {
        self.0
    }
}

/// Deterministic, non-adversarial identity of rewritten/base line programs,
/// nvdisasm, and probe generation. Collisions can lose annotations; bounded
/// serve guards wrong KEEP.
fn probe_cache_key(
    input_bytes: &[u8],
    probed_lines: &[u8],
    markers: usize,
    nvdisasm: &str,
) -> String {
    let mut h = Fnv64::new();
    h.write_u32(7); // probe generation: bump when the probe or the kept stream changes
                    // The bytes the probe actually reads decide the verdict.
    h.write_len_prefixed(probed_lines);
    h.write_len_prefixed(nvdisasm.as_bytes());
    // The BINARY's identity too, not just its spelling: a CUDA upgrade at the
    // same path must not inherit old verdicts.
    let resolved = if nvdisasm.contains('/') {
        Some(std::path::PathBuf::from(nvdisasm))
    } else {
        std::env::var("PATH").ok().and_then(|paths| {
            std::env::split_paths(&paths)
                .map(|d| d.join(nvdisasm))
                .find(|c| c.is_file())
        })
    };
    if let Some(meta) = resolved.and_then(|p| std::fs::metadata(p).ok()) {
        h.write_u8(1);
        h.write_u64(meta.len());
        if let Ok(m) = meta.modified() {
            if let Ok(d) = m.duration_since(std::time::UNIX_EPOCH) {
                h.write_u8(1);
                h.write_u128(d.as_nanos());
            } else {
                h.write_u8(0);
            }
        } else {
            h.write_u8(0);
        }
    } else {
        h.write_u8(0);
    }
    let mut total = 0usize;
    if let Ok(scan) = cuda_parsers::elf::Elf::scan_headers(input_bytes) {
        h.write_u8(1);
        for name in PROBE_LINE_SECTIONS {
            if let Some(i) = scan.find_section(name) {
                if let Ok(d) = scan.section_data(i) {
                    h.write_u8(1);
                    h.write_len_prefixed(d);
                    total = total.saturating_add(d.len());
                    continue;
                }
            }
            h.write_u8(0);
        }
    } else {
        h.write_u8(0);
    }
    format!("{:016x}-{}-{}", h.finish(), total, markers)
}

fn probe_cache_get(path: &Path, key: &str) -> Option<bool> {
    let text = std::fs::read_to_string(path).ok()?;
    for line in text.lines() {
        let mut it = line.split_whitespace();
        if it.next() == Some(key) {
            return match it.next() {
                Some("drop") => Some(true),
                Some("keep") => Some(false),
                _ => None,
            };
        }
    }
    None
}

#[cfg(unix)]
struct ProbeCacheLock(#[allow(dead_code)] std::fs::File);

#[cfg(unix)]
impl ProbeCacheLock {
    fn acquire(cache_path: &Path) -> Option<Self> {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn flock(fd: i32, operation: i32) -> i32;
        }
        const LOCK_EX: i32 = 2;
        let file_name = cache_path.file_name()?.to_string_lossy();
        let lock_path = cache_path.with_file_name(format!(".{file_name}.lock"));
        let file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(lock_path)
            .ok()?;
        // SAFETY: `file.as_raw_fd()` is an open descriptor owned by `file`.
        if unsafe { flock(file.as_raw_fd(), LOCK_EX) } != 0 {
            return None;
        }
        Some(Self(file))
    }
}

fn probe_cache_put(path: &Path, key: &str, drop: bool) {
    #[cfg(unix)]
    let _lock = ProbeCacheLock::acquire(path);

    let mut lines: Vec<String> = std::fs::read_to_string(path)
        .map(|t| t.lines().map(str::to_string).collect())
        .unwrap_or_default();
    lines.retain(|l| l.split_whitespace().next() != Some(key));
    lines.push(format!("{key} {}", if drop { "drop" } else { "keep" }));
    let start = lines.len().saturating_sub(64);
    let body = lines[start..].join("\n") + "\n";
    let tmp = path.with_extension(format!("tmp.{}", unique_tmp_tag()));
    if std::fs::write(&tmp, body)
        .and_then(|()| std::fs::rename(&tmp, path))
        .is_err()
    {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// Write `bytes` to `out` through a sibling temp file plus atomic rename.
/// A failed write (ENOSPC, bad path) then leaves no partial output, and an
/// existing `out` keeps its old bytes.
fn write_atomic(out: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let dir = match out.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => std::path::PathBuf::from("."),
    };
    let base = out
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "out".to_string());
    let tmp = dir.join(format!(".{base}.tmp.{}", unique_tmp_tag()));
    let r = std::fs::write(&tmp, bytes).and_then(|()| std::fs::rename(&tmp, out));
    if r.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    r.map_err(|e| std::io::Error::new(e.kind(), format!("writing {}: {e}", out.display())))
}

fn usage(m: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("usage: {m}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two mappings of the same base with the same marker count must get
    /// their OWN verdict: one may melt nvdisasm where the other does not.
    #[test]
    fn probe_key_follows_the_probed_line_program() {
        let base = b"one base cubin";
        let tool = "/no/such/nvdisasm";
        let a = probe_cache_key(base, b"line program A", 40, tool);
        let b = probe_cache_key(base, b"line program B!", 40, tool);
        let c = probe_cache_key(base, b"line program B?", 40, tool);
        assert_ne!(a, b, "different line programs share a verdict");
        assert_ne!(b, c, "same-length line programs share a verdict");
        assert_eq!(
            a,
            probe_cache_key(base, b"line program A", 40, tool),
            "the same probe input must hit the same verdict"
        );
    }

    #[test]
    fn probe_key_is_deterministic_and_length_prefixed() {
        let a = probe_cache_key(b"base", b"abc", 40, "/no/such/nvdisasm");
        let b = probe_cache_key(b"base", b"ab", 40, "c/no/such/nvdisasm");
        assert_ne!(a, b);
        assert_eq!(a, probe_cache_key(b"base", b"abc", 40, "/no/such/nvdisasm"));
    }

    /// A new nvdisasm at the SAME path must not inherit old verdicts.
    #[test]
    fn probe_key_follows_the_nvdisasm_binary() {
        let dir = std::env::temp_dir().join(format!("cuda-edit-key-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bin = dir.join("nvdisasm");
        std::fs::write(&bin, b"#!/bin/sh\nexit 0\n").unwrap();
        let tool = bin.to_str().unwrap();
        let k1 = probe_cache_key(b"base", b"lines", 40, tool);
        // Same path, different binary.
        std::fs::write(&bin, b"#!/bin/sh\nexit 0 # rebuilt\n").unwrap();
        let k2 = probe_cache_key(b"base", b"lines", 40, tool);
        assert_ne!(k1, k2, "a replaced nvdisasm kept its verdicts");
        // Same path, same size, later mtime — inside one second, so this
        // also proves the key uses nanoseconds.
        let t0 = std::fs::metadata(&bin).unwrap().modified().unwrap();
        let t1 = t0 + std::time::Duration::from_millis(250);
        std::fs::File::options()
            .write(true)
            .open(&bin)
            .unwrap()
            .set_modified(t1)
            .unwrap();
        let t2 = std::fs::metadata(&bin).unwrap().modified().unwrap();
        assert_ne!(
            t2, t0,
            "this filesystem dropped the sub-second mtime, so it cannot judge the key"
        );
        assert_ne!(
            k2,
            probe_cache_key(b"base", b"lines", 40, tool),
            "a rebuilt nvdisasm of the same size kept its verdicts"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn probe_cache_put_preserves_concurrent_keys_and_leaves_no_temps() {
        let dir = std::env::temp_dir().join(format!("cuda-edit-put-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cache = dir.join("probe.cache");
        let n_threads = 6;
        let per_thread = 8;
        std::thread::scope(|s| {
            for t in 0..n_threads {
                let cache = &cache;
                s.spawn(move || {
                    for i in 0..per_thread {
                        let key = format!("k_{t}_{i:02}");
                        probe_cache_put(cache, &key, (t + i) % 2 == 0);
                    }
                });
            }
        });
        let content = std::fs::read_to_string(&cache).unwrap();
        for t in 0..n_threads {
            for i in 0..per_thread {
                let verdict = if (t + i) % 2 == 0 { "drop" } else { "keep" };
                let expected = format!("k_{t}_{i:02} {verdict}");
                assert!(
                    content.lines().any(|l| l == expected),
                    "missing {expected} in:\n{content}"
                );
            }
        }
        let leftover_temps: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains(".tmp."))
            .collect();
        assert!(leftover_temps.is_empty(), "leftover temps: {leftover_temps:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
