// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

use std::collections::HashSet;
use std::io;
use std::path::Path;

use crate::cubin::Cubin;
use crate::elf::Elf;
use crate::fatbin;

use super::host_elf::{fatbin_span_len, host_fatbin_offsets};
use super::manifest::{
    detect_kind, fnv1a, kernel_file_stem, Compression, CubinRecord, InputKind, KernelRecord,
    Manifest,
};
use super::{io_err, map_elf_err};

/// A cubin discovered in the input, with the absolute file offset of its bytes.
pub(super) struct FoundCubin {
    pub(super) fatbin_offset: u64,
    pub(super) elf_index: usize,
    pub(super) payload_offset: u64,
    pub(super) slot_size: u64,
    pub(super) compression: Compression,
    pub(super) sm: u32,
    /// Decoded (decompressed) cubin bytes.
    pub(super) bytes: Vec<u8>,
}

/// The fatbin span bytes a host binary may have walked per input byte. It bounds work, not output: the
/// fatbins nvcc writes into a host binary do not overlap, so their spans add up to at most the input's
/// length, and only nested headers sharing one entry list can pass it.
pub(super) const MAX_SPAN_WALK_PER_INPUT_BYTE: u64 = 256;

/// Container offsets refer to the original input; raw cubins occupy their whole file.
pub(super) fn find_cubins(data: &[u8], kind: InputKind) -> io::Result<Vec<FoundCubin>> {
    let mut out = Vec::new();
    match kind {
        InputKind::Cubin => {
            let elf = Elf::parse(data).map_err(map_elf_err)?;
            out.push(FoundCubin {
                fatbin_offset: 0,
                elf_index: 0,
                payload_offset: 0,
                // A raw cubin owns the whole file: the "slot" is unbounded so a
                // grown cubin still fits (apply just writes it out).
                slot_size: u64::MAX,
                compression: Compression::None,
                sm: elf.header.sm_arch(),
                bytes: data.to_vec(),
            });
        }
        InputKind::Fatbin => collect_from_fatbin(data, 0, &mut out)?,
        InputKind::HostElf => {
            let elf = Elf::parse(data).map_err(map_elf_err)?;
            let mut fatbins = Vec::new();
            for off in host_fatbin_offsets(&elf, data)? {
                let len = fatbin_span_len(data, off)?;
                let start = usize::try_from(off).map_err(|_| io_err("fatbin offset overflow"))?;
                let end = start
                    .checked_add(len)
                    .ok_or_else(|| io_err("fatbin span overflows usize"))?;
                fatbins.push((off, &data[start..end]));
            }
            // Nested fatbin headers can share one entry list, so each fatbin's own check does not bound
            // the binary. Before decoding any, every fatbin's span is charged to a work bound, because
            // thousands of headers sharing one list of empty entries keep no payload but each walks the
            // whole list, and every fatbin's declared payload is charged to the binary's decode ceiling.
            let walk_bound = (data.len() as u64).saturating_mul(MAX_SPAN_WALK_PER_INPUT_BYTE);
            let (mut walked, mut declared) = (0u64, 0u64);
            for (off, fb) in &fatbins {
                walked = walked.saturating_add(fb.len() as u64);
                if walked > walk_bound {
                    return Err(io_err(format!(
                        "fatbin: the fatbin spans to walk, {walked} bytes by the one at offset {off:#x}, \
                         pass {MAX_SPAN_WALK_PER_INPUT_BYTE} bytes per input byte (nested fatbin headers \
                         sharing one entry list)"
                    )));
                }
                let bytes = fatbin::payload_bytes(fb).map_err(|e| {
                    io_err(format!(
                        "fatbin at file offset {off:#x}: {e} (offsets inside this fatbin)"
                    ))
                })?;
                declared = declared.saturating_add(bytes);
                fatbin::check_decode_ceiling(declared).map_err(|e| {
                    io_err(format!(
                        "fatbin at file offset {off:#x} (cumulative across host binary fatbins): {e}"
                    ))
                })?;
            }
            for (off, fb) in fatbins {
                collect_from_fatbin(fb, off, &mut out)?;
            }
        }
    }
    Ok(out)
}

fn collect_from_fatbin(
    fb: &[u8],
    fb_file_offset: u64,
    out: &mut Vec<FoundCubin>,
) -> io::Result<()> {
    let mut elf_index = 0usize;
    // The fatbin's own offsets are relative to its start, so a refusal names where it starts too.
    let entries = fatbin::parse(fb).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("fatbin at file offset {fb_file_offset:#x}: {e} (offsets inside this fatbin)"),
        )
    })?;
    for e in entries {
        if !e.is_elf() {
            continue;
        }
        out.push(FoundCubin {
            fatbin_offset: fb_file_offset,
            elf_index,
            payload_offset: fb_file_offset + e.payload_offset as u64,
            slot_size: e.padded_payload_size as u64,
            compression: Compression::from_flags(e.flags),
            sm: e.sm_version,
            bytes: e.payload,
        });
        elf_index += 1;
    }
    Ok(())
}

/// Decompose `input` into an editable directory `outdir` and write the manifest.
pub fn dump(input: &Path, outdir: &Path) -> io::Result<Manifest> {
    dump_impl(input, outdir, true)
}

/// Decompose bytes and metadata without spawning the informational disassembler.
/// Consumers that already disassemble or validate the cubin use this path.
pub fn dump_without_disasm(input: &Path, outdir: &Path) -> io::Result<Manifest> {
    dump_impl(input, outdir, false)
}

fn dump_impl(input: &Path, outdir: &Path, disasm: bool) -> io::Result<Manifest> {
    let data = std::fs::read(input)?;
    let kind = detect_kind(&data).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "input is neither a cubin, a fatbin, nor an ELF with .nv_fatbin",
        )
    })?;
    std::fs::create_dir_all(outdir)?;

    let found = find_cubins(&data, kind)?;
    let mut records = Vec::new();
    for (idx, fc) in found.iter().enumerate() {
        let dir = format!("cubin{idx}");
        let cdir = outdir.join(&dir);
        std::fs::create_dir_all(&cdir)?;
        std::fs::write(cdir.join("cubin.cubin"), &fc.bytes)?;

        // Per-kernel raw bytes + a whole-cubin disassembly reference. Sanitized
        // names are disambiguated so two kernels never share one file.
        let cb = Cubin::parse(&fc.bytes)?;
        let mut kernels = Vec::new();
        let mut used = HashSet::new();
        for (ki, k) in cb.kernels().iter().enumerate() {
            let mut stem = kernel_file_stem(&k.name);
            if used.contains(&stem) {
                let mut n = ki;
                while used.contains(&format!("{stem}_{n}")) {
                    n += 1;
                }
                stem = format!("{stem}_{n}");
            }
            used.insert(stem.clone());
            let bin = format!("{stem}.bin");
            std::fs::write(cdir.join(&bin), &cb.elf.sections[k.text_section].data)?;
            // A map left by an earlier dump describes an edit of a body that
            // was just overwritten; `apply` would consume it.
            let _ = std::fs::remove_file(cdir.join(format!("{stem}.map")));
            kernels.push(KernelRecord {
                name: k.name.clone(),
                bin,
                orig_len: k.size,
            });
        }
        // Never leave an earlier dump's listing beside these bytes.
        let _ = std::fs::remove_file(cdir.join("disasm.txt"));
        if disasm {
            write_disasm(&cdir, &cdir.join("cubin.cubin"));
        }

        records.push(CubinRecord {
            idx,
            dir,
            fatbin_offset: fc.fatbin_offset,
            elf_index: fc.elf_index,
            payload_offset: fc.payload_offset,
            slot_size: fc.slot_size,
            compression: fc.compression,
            sm: fc.sm,
            cubin_len: fc.bytes.len() as u64,
            kernels,
        });
    }

    let manifest = Manifest {
        input_path: std::fs::canonicalize(input)
            .unwrap_or_else(|_| input.to_path_buf())
            .to_string_lossy()
            .into_owned(),
        input_len: data.len() as u64,
        input_fnv1a: fnv1a(&data),
        kind,
        cubins: records,
    };
    std::fs::write(outdir.join("manifest.txt"), manifest.to_text())?;
    std::fs::write(outdir.join("manifest.json"), manifest.to_json())?;
    Ok(manifest)
}

/// The disassembler to run: `$NVDISASM` when set and non-empty, else
/// `nvdisasm` on `PATH`. An empty value is unset, not a command named "".
fn nvdisasm_program(env: Option<std::ffi::OsString>) -> std::ffi::OsString {
    env.filter(|v| !v.is_empty())
        .unwrap_or_else(|| "nvdisasm".into())
}

/// Best-effort whole-cubin disassembly (informational; never read back), by
/// `$NVDISASM`, else `nvdisasm` on `PATH`.
fn write_disasm(cdir: &Path, cubin_path: &Path) {
    let nvdisasm = nvdisasm_program(std::env::var_os("NVDISASM"));
    let out = std::process::Command::new(nvdisasm)
        .arg("-c")
        .arg(cubin_path)
        .output();
    if let Ok(o) = out {
        if o.status.success() {
            let _ = std::fs::write(cdir.join("disasm.txt"), o.stdout);
        }
    }
}

#[cfg(test)]
mod nvdisasm_program_tests {
    use super::nvdisasm_program;

    /// Empty `NVDISASM=` must fall back to `PATH` rather than attempting to spawn `""` and
    /// silently skipping the dump listing.
    #[test]
    fn empty_nvdisasm_falls_back_to_path() {
        assert_eq!(nvdisasm_program(None), "nvdisasm");
        assert_eq!(nvdisasm_program(Some("".into())), "nvdisasm");
        assert_eq!(
            nvdisasm_program(Some("/opt/cuda/bin/nvdisasm".into())),
            "/opt/cuda/bin/nvdisasm"
        );
    }
}
