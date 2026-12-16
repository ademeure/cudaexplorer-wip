// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

use std::collections::{BTreeMap, HashMap};
use std::io::{self, Write};
use std::path::Path;

use crate::cubin::Cubin;
use crate::fatbin;
use crate::json::json_string;
use crate::jumptable::TableCopyReport;

use super::dump::{find_cubins, FoundCubin};
use super::host_elf::{fatbin_span_len, place_grown_host_fatbin};
use super::manifest::{
    fnv1a, load_manifest, sanitize, Compression, CubinRecord, InputKind, KernelRecord, Manifest,
};
use super::map_file::parse_map;
use super::{io_err, map_fatbin_err};

/// Options for [`apply`].
#[derive(Clone, Debug, Default)]
pub struct ApplyOptions {
    /// Assembler receives SASS on stdin and CUDA_EDIT_* context.
    /// Code comes from stdout, or DEST_BIN if stdout is empty; ORIG_BIN and DEST_BIN are distinct.
    pub assembler_cmd: Option<String>,
    /// Proceed even if the input file's fingerprint no longer matches the
    /// manifest (offsets may be stale — use with care).
    pub force: bool,
}

/// What [`apply`] changed.
#[derive(Clone, Debug, Default)]
pub struct ApplyReport {
    pub changed_kernels: Vec<String>,
    pub changed_cubins: Vec<String>,
    pub rewritten_cubins: usize,
    pub grown_cubins: usize,
    pub bytes_written: usize,
    /// One entry per kernel whose `.map` copied jump tables (`jtcopy`).
    pub table_copies: Vec<KernelTableCopy>,
}

/// A kernel's jump-table copy, for the `jtcopy@1` line.
#[derive(Clone, Debug)]
pub struct KernelTableCopy {
    /// The dump's cubin directory (`cubinN`) and the kernel's name.
    pub cubin_dir: String,
    pub kernel: String,
    pub report: TableCopyReport,
}

impl KernelTableCopy {
    /// The `jtcopy@1` JSON object: the kernel, the section, `offset` (S, the
    /// amount every copied `LDC c[0x2][...]` immediate adds), the section's
    /// size before and after, and each copy (original and copy BRX, both
    /// runs' byte offsets, the copy's targets and the words written).
    pub fn to_json(&self) -> String {
        let r = &self.report;
        let list = |v: &[u32]| {
            v.iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        };
        let copies = r
            .copies
            .iter()
            .map(|c| {
                format!(
                    "{{\"brx\": {}, \"copy\": {}, \"run\": {}, \"copy_run\": {}, \"targets\": [{}], \"entries\": [{}]}}",
                    c.brx,
                    c.copy,
                    c.run,
                    c.copy_run,
                    list(&c.targets),
                    list(&c.entries)
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "{{\"kernel\": {}, \"cubin\": {}, \"section\": {}, \"offset\": {}, \"bytes_before\": {}, \"bytes_after\": {}, \"copies\": [{}]}}",
            json_string(&self.kernel),
            json_string(&self.cubin_dir),
            json_string(&r.section),
            r.offset,
            r.bytes_before,
            r.bytes_after,
            copies
        )
    }
}

/// `apply` writes through `out` itself, so a symlinked or hard-linked output gets the new bytes
/// where it points, and a read-only one refuses, as callers have always seen.
fn write_output_like_input(
    out: &Path,
    bytes: &[u8],
    permissions: &std::fs::Permissions,
) -> io::Result<usize> {
    std::fs::write(out, bytes)?;
    std::fs::set_permissions(out, permissions.clone())?;
    Ok(bytes.len())
}

/// Produce the new bytes for one kernel: run the assembler over `<name>.sass`
/// if one is configured and the file exists, otherwise read `<name>.bin`.
fn kernel_new_bytes(
    cdir: &Path,
    c: &CubinRecord,
    k: &KernelRecord,
    orig_text: &[u8],
    opts: &ApplyOptions,
) -> io::Result<Vec<u8>> {
    let stem = k.bin.strip_suffix(".bin").unwrap_or(&k.bin);
    let sass = cdir.join(format!("{stem}.sass"));
    if let Some(cmd) = &opts.assembler_cmd {
        if sass.exists() {
            return run_assembler(cmd, &sass, cdir, c, k, stem, orig_text);
        }
    }
    std::fs::read(cdir.join(&k.bin))
}

/// Feed `sass_path`'s contents to `cmd` on stdin; its stdout is the bytes.
fn run_assembler(
    cmd: &str,
    sass_path: &Path,
    cdir: &Path,
    c: &CubinRecord,
    k: &KernelRecord,
    stem: &str,
    orig_text: &[u8],
) -> io::Result<Vec<u8>> {
    use std::process::{Command, Stdio};
    let src = std::fs::read(sass_path)?;
    let tmp_stem = sanitize(stem);
    let pid = std::process::id();
    let orig_path = cdir.join(format!(".{tmp_stem}.cuda-edit.{pid}.orig.bin"));
    let dest_path = cdir.join(format!(".{tmp_stem}.cuda-edit.{pid}.out.bin"));
    let map_path = cdir.join(format!("{stem}.map"));
    let _ = std::fs::remove_file(&orig_path);
    let _ = std::fs::remove_file(&dest_path);
    std::fs::write(&orig_path, orig_text)?;

    let result = (|| {
        let mut child = Command::new("sh")
            .arg("-c")
            .arg(cmd)
            .env("CUDA_EDIT_KERNEL_NAME", &k.name)
            .env("CUDA_EDIT_SM", format!("sm_{}", c.sm))
            .env("CUDA_EDIT_ORIG_BIN", &orig_path)
            .env("CUDA_EDIT_DEST_BIN", &dest_path)
            .env("CUDA_EDIT_MAP", &map_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut stdin = child.stdin.take().ok_or_else(|| io_err("assembler stdin"))?;
        let (write_res, out) = std::thread::scope(|s| {
            let writer = s.spawn(move || stdin.write_all(&src));
            let out = child.wait_with_output();
            let write_res = match writer.join() {
                Ok(r) => r,
                Err(_) => Err(io::Error::other("assembler stdin thread panicked")),
            };
            (write_res, out)
        });
        let out = out?;
        if !out.status.success() {
            return Err(io_err(format!("assembler `{cmd}` failed: {}", out.status)));
        }
        if let Err(e) = write_res {
            if e.kind() != io::ErrorKind::BrokenPipe {
                return Err(e);
            }
        }
        if out.stdout.is_empty() {
            return std::fs::read(&dest_path).map_err(|e| {
                io_err(format!(
                    "assembler `{cmd}` wrote no stdout and did not write CUDA_EDIT_DEST_BIN ({}): {e}",
                    dest_path.display()
                ))
            });
        }
        Ok(out.stdout)
    })();

    let _ = std::fs::remove_file(&orig_path);
    let _ = std::fs::remove_file(&dest_path);
    result
}

fn original_cubin<'a>(found: &'a [FoundCubin], c: &CubinRecord) -> io::Result<&'a FoundCubin> {
    let fc = found
        .get(c.idx)
        .ok_or_else(|| io_err(format!("manifest references missing cubin {}", c.idx)))?;
    if fc.fatbin_offset != c.fatbin_offset
        || fc.elf_index != c.elf_index
        || fc.payload_offset != c.payload_offset
        || fc.compression != c.compression
        || fc.sm != c.sm
    {
        return Err(io_err(format!(
            "manifest cubin {} no longer matches the input layout; re-dump before applying",
            c.idx
        )));
    }
    Ok(fc)
}

fn reject_kernel_edits_with_whole_cubin(
    dir: &Path,
    c: &CubinRecord,
    orig: &[u8],
    opts: &ApplyOptions,
) -> io::Result<()> {
    let cdir = dir.join(&c.dir);
    let cb = Cubin::parse(orig)?;
    let texts = text_sections(&cb);
    for k in &c.kernels {
        let stem = k.bin.strip_suffix(".bin").unwrap_or(&k.bin);
        let map_path = cdir.join(format!("{stem}.map"));
        if map_path.exists() {
            return Err(io_err(format!(
                "{}: whole-cubin replacement cannot be combined with kernel-level edit file {}",
                cdir.join("cubin.cubin").display(),
                map_path.display()
            )));
        }
        let sass_path = cdir.join(format!("{stem}.sass"));
        if opts.assembler_cmd.is_some() && sass_path.exists() {
            return Err(io_err(format!(
                "{}: whole-cubin replacement cannot be combined with assembler source {}",
                cdir.join("cubin.cubin").display(),
                sass_path.display()
            )));
        }
        let bin_path = cdir.join(&k.bin);
        if !bin_path.exists() {
            continue;
        }
        let text = *texts
            .get(&k.name)
            .ok_or_else(|| io_err(format!("kernel {} vanished", k.name)))?;
        let orig_text = &cb.elf.sections[text].data;
        if std::fs::read(&bin_path)? != *orig_text {
            return Err(io_err(format!(
                "{}: whole-cubin replacement cannot be combined with changed kernel bin {}",
                cdir.join("cubin.cubin").display(),
                bin_path.display()
            )));
        }
    }
    Ok(())
}

/// Each kernel's `.text` section by name, a name's first as `Cubin::kernel` finds it: read
/// once per cubin and after each rewrite, not once per kernel.
fn text_sections(cb: &Cubin) -> HashMap<String, usize> {
    cb.kernels()
        .into_iter()
        .rev()
        .map(|k| (k.name, k.text_section))
        .collect()
}

fn whole_cubin_replacement(
    dir: &Path,
    c: &CubinRecord,
    orig: &[u8],
    opts: &ApplyOptions,
) -> io::Result<Option<Vec<u8>>> {
    let cdir = dir.join(&c.dir);
    let path = cdir.join("cubin.cubin");
    let edited = std::fs::read(&path)?;
    if edited == orig {
        return Ok(None);
    }
    let replacement = Cubin::parse(&edited)?;
    let sm = replacement.sm_arch();
    if sm != c.sm {
        return Err(io_err(format!(
            "{}: replacement cubin is sm_{sm}, but manifest slot {} is sm_{}",
            path.display(),
            c.idx,
            c.sm
        )));
    }
    reject_kernel_edits_with_whole_cubin(dir, c, orig, opts)?;
    Ok(Some(edited))
}

/// Rebuild one cubin from its dumped directory, applying every changed kernel.
/// Returns `None` when nothing changed (so the original bytes are kept exactly).
fn rebuild_cubin(
    dir: &Path,
    c: &CubinRecord,
    orig: &[u8],
    opts: &ApplyOptions,
    report: &mut ApplyReport,
) -> io::Result<Option<Vec<u8>>> {
    let cdir = dir.join(&c.dir);
    let mut cb = Cubin::parse(orig)?;
    let mut texts = text_sections(&cb);
    let mut any = false;
    for k in &c.kernels {
        let text = *texts
            .get(&k.name)
            .ok_or_else(|| io_err(format!("kernel {} vanished", k.name)))?;
        let orig_text = cb.elf.sections[text].data.clone();
        let new_bytes = kernel_new_bytes(&cdir, c, k, &orig_text, opts)?;
        let stem = k.bin.strip_suffix(".bin").unwrap_or(&k.bin);
        let map_path = cdir.join(format!("{stem}.map"));
        if map_path.exists() {
            let map_text = std::fs::read_to_string(&map_path)?;
            let (instrs, res, tables) = parse_map(&map_text, &new_bytes, orig_text.len() as u32)?;
            any = true;
            report.changed_kernels.push(k.name.clone());
            if let Some(copy) = cb.rewrite_kernel_with_tables(&k.name, &instrs, &res, &tables)? {
                report.table_copies.push(KernelTableCopy {
                    cubin_dir: c.dir.clone(),
                    kernel: k.name.clone(),
                    report: copy,
                });
            }
        } else if new_bytes == orig_text {
            continue; // unchanged
        } else if new_bytes.len() == orig_text.len() {
            any = true;
            report.changed_kernels.push(k.name.clone());
            // Same-length opcode patch: instruction i stays at offset i. No
            // metadata moves; just swap the bytes.
            cb.replace_kernel_text(&k.name, new_bytes, Some)?;
        } else {
            return Err(io_err(format!(
                "kernel {} changed length ({} -> {} bytes) but has no {stem}.map; a \
                 length-changing edit needs a provenance map (see TOOLCHAIN.md)",
                k.name,
                orig_text.len(),
                new_bytes.len(),
            )));
        }
        // a rewrite renames sections when the name table is itself edited bytes
        texts = text_sections(&cb);
    }
    if !any {
        return Ok(None);
    }
    // A rewrite can leave internal helper symbols beyond the new text.
    // Only byte-identical input diagnostics are exempt from refusal.
    let introduced = cb.introduced_diagnostics(orig)?;
    if !introduced.is_empty() {
        return Err(io_err(format!(
            "{}: the edited cubin failed validate(): {}",
            cdir.display(),
            introduced.join("; ")
        )));
    }
    Ok(Some(cb.try_to_bytes()?))
}

/// Regenerate an output artifact from an edited dump directory, rewriting only
/// what changed. The model and the limits of each regeneration layer are in TOOLCHAIN.md.
pub fn apply(dir: &Path, out: &Path, opts: &ApplyOptions) -> io::Result<ApplyReport> {
    let manifest = load_manifest(dir)?;
    let mut input = std::fs::read(&manifest.input_path)?;
    let input_permissions = std::fs::metadata(&manifest.input_path)?.permissions();
    if !opts.force
        && (input.len() as u64 != manifest.input_len || fnv1a(&input) != manifest.input_fnv1a)
    {
        return Err(io_err(format!(
            "input `{}` changed since dump (length/fingerprint mismatch); \
             re-dump or pass force to override",
            manifest.input_path
        )));
    }
    let mut report = ApplyReport::default();
    let original_cubins = find_cubins(&input, manifest.kind)?;

    // Compute the edited bytes of every cubin (None = unchanged).
    let mut edits: Vec<(usize, Vec<u8>)> = Vec::new();
    for c in &manifest.cubins {
        let orig = &original_cubin(&original_cubins, c)?.bytes;
        if let Some(new_bytes) = whole_cubin_replacement(dir, c, orig, opts)? {
            // Judged against the input itself, never the dump's
            // (replaceable) cubin.cubin
            crate::suspended::check_cubin(orig, &new_bytes)?;
            report.changed_cubins.push(c.dir.clone());
            edits.push((c.idx, new_bytes));
        } else if let Some(new_bytes) = rebuild_cubin(dir, c, orig, opts, &mut report)? {
            crate::suspended::check_cubin(orig, &new_bytes)?;
            edits.push((c.idx, new_bytes));
        }
    }

    if edits.is_empty() {
        report.bytes_written = write_output_like_input(out, &input, &input_permissions)?;
        return Ok(report);
    }
    report.rewritten_cubins = edits.len();

    // Rebuild each fatbin once, composing all resized/recompressed entries.
    let mut groups: BTreeMap<u64, Vec<(&CubinRecord, &Vec<u8>)>> = BTreeMap::new();
    for (idx, bytes) in &edits {
        let c = cubin_rec(&manifest, *idx)?;
        groups.entry(c.fatbin_offset).or_default().push((c, bytes));
    }
    // Count growth from re-encoded size, not the original compressed slot size.

    match manifest.kind {
        InputKind::Cubin => {
            // The cubin is the whole file: write the (possibly grown) bytes.
            let (_, bytes) = &edits[0];
            if bytes.len() as u64 > manifest.input_len {
                report.grown_cubins += 1;
            }
            report.bytes_written = write_output_like_input(out, bytes, &input_permissions)?;
        }
        InputKind::Fatbin => {
            // The whole input is one fatbin: rebuild it with every edit.
            let empty = Vec::new();
            let group = groups.values().next().unwrap_or(&empty);
            let fb = rebuild_fatbin(&input, group)?;
            if fb.len() > input.len() {
                report.grown_cubins += group.len();
            }
            report.bytes_written = write_output_like_input(out, &fb, &input_permissions)?;
        }
        InputKind::HostElf => {
            for (foff, group) in &groups {
                let orig_len = fatbin_span_len(&input, *foff)?;
                let s = *foff as usize;
                let orig_fb = input[s..s + orig_len].to_vec();
                let new_fb = rebuild_fatbin(&orig_fb, group)?;
                if new_fb.len() <= orig_len {
                    // Fits the fatbin's original footprint: overwrite + zero-pad,
                    // so every other fatbin keeps its position.
                    input[s..s + new_fb.len()].copy_from_slice(&new_fb);
                    for b in input[s + new_fb.len()..s + orig_len].iter_mut() {
                        *b = 0;
                    }
                } else {
                    report.grown_cubins += group.len();
                    place_grown_host_fatbin(&mut input, *foff, &new_fb)?;
                }
            }
            report.bytes_written = write_output_like_input(out, &input, &input_permissions)?;
        }
    }
    Ok(report)
}

fn cubin_rec(m: &Manifest, idx: usize) -> io::Result<&CubinRecord> {
    m.cubins
        .iter()
        .find(|c| c.idx == idx)
        .ok_or_else(|| io_err(format!("manifest references missing cubin {idx}")))
}

/// ELF-entry indices remain stable across resizes. Raw/zstd edits are supported; LZ4 edits refuse.
fn rebuild_fatbin(orig_fb: &[u8], group: &[(&CubinRecord, &Vec<u8>)]) -> io::Result<Vec<u8>> {
    let mut fb = orig_fb.to_vec();
    for (c, bytes) in group {
        if c.compression == Compression::Lz4 {
            return Err(io_err(format!(
                "cubin {} is LZ4-compressed; this crate ships no LZ4 compressor \
                 (recompile that arch uncompressed or with zstd: --compress-mode=size)",
                c.idx
            )));
        }
        fb = fatbin::replace_elf_payload(&fb, c.elf_index, bytes).map_err(map_fatbin_err)?;
    }
    Ok(fb)
}
