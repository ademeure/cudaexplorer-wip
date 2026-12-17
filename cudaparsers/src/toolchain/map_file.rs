// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

use std::collections::{HashMap, HashSet};
use std::io;

use crate::cubin::{Instruction, ResourceEdit};
use crate::jumptable::{TableCopy, TableEdit, TableRun};

use super::io_err;

/// Only stride-1 attributes rewrite_kernel can register are accepted in .map files.
fn attr_by_name(s: &str) -> Option<u8> {
    use crate::nvinfo::attr::*;
    Some(match s {
        "EXIT_INSTR_OFFSETS" | "EXIT" => EXIT_INSTR_OFFSETS,
        "S2RCTAID_INSTR_OFFSETS" | "S2RCTAID" => S2RCTAID_INSTR_OFFSETS,
        "LD_CACHEMOD_INSTR_OFFSETS" | "LD_CACHEMOD" => LD_CACHEMOD_INSTR_OFFSETS,
        "ATOM_SYS_INSTR_OFFSETS" | "ATOM_SYS" => ATOM_SYS_INSTR_OFFSETS,
        "COOP_GROUP_INSTR_OFFSETS" | "COOP_GROUP" => COOP_GROUP_INSTR_OFFSETS,
        "ATOMF16_EMUL_INSTR_OFFSETS" | "ATOMF16_EMUL" => ATOMF16_EMUL_INSTR_OFFSETS,
        "INT_WARP_WIDE_INSTR_OFFSETS" | "INT_WARP_WIDE" => INT_WARP_WIDE_INSTR_OFFSETS,
        "COROUTINE_RESUME_ID_OFFSETS" | "COROUTINE_RESUME" => COROUTINE_RESUME_ID_OFFSETS,
        "SYSCALL_OFFSETS" | "SYSCALL" => SYSCALL_OFFSETS,
        "JUMPTABLE_RELOCS" => JUMPTABLE_RELOCS,
        _ => return None,
    })
}

/// Parse provenance/resources against the replacement body (TOOLCHAIN.md).
pub(super) fn parse_map(
    text: &str,
    bin: &[u8],
    orig_len: u32,
) -> io::Result<(Vec<Instruction>, ResourceEdit, TableEdit)> {
    if !bin.len().is_multiple_of(16) {
        return Err(io_err("kernel body length is not a multiple of 16"));
    }
    let n = bin.len() / 16;
    let mut res = ResourceEdit::default();
    let mut tables = TableEdit::default();
    let mut instr_lines: Vec<(usize, &str)> = Vec::new();
    let mut resource_header_lines = HashMap::new();
    for (raw_line_no, raw) in text.lines().enumerate() {
        let line_no = raw_line_no + 1;
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut it = line.split_whitespace();
        let Some(head) = it.next() else {
            continue;
        };
        match head {
            "regcount" => {
                if let Some(prev) = resource_header_lines.insert(head, line_no) {
                    return Err(io_err(format!(
                        "map line {line_no}: duplicate {head} header (previous line {prev})"
                    )));
                }
                res.regcount = Some(parse_map_u32(line_no, head, &mut it)?);
            }
            "shared" => {
                if let Some(prev) = resource_header_lines.insert(head, line_no) {
                    return Err(io_err(format!(
                        "map line {line_no}: duplicate {head} header (previous line {prev})"
                    )));
                }
                res.shared_bytes = Some(parse_map_u64(line_no, head, &mut it)?);
            }
            "frame" => {
                if let Some(prev) = resource_header_lines.insert(head, line_no) {
                    return Err(io_err(format!(
                        "map line {line_no}: duplicate {head} header (previous line {prev})"
                    )));
                }
                res.frame_size = Some(parse_map_u32(line_no, head, &mut it)?);
            }
            "jtcopy-offset" => {
                if let Some(prev) = resource_header_lines.insert(head, line_no) {
                    return Err(io_err(format!(
                        "map line {line_no}: duplicate {head} header (previous line {prev})"
                    )));
                }
                tables.copy_offset = Some(parse_map_u32(line_no, head, &mut it)?);
            }
            "jtcopy" => {
                // jtcopy <brx> <copy> <target>...: the input BRX, the copy's
                // BRX and its targets (new-body offsets, record order)
                let words: Vec<u32> = it
                    .map(|w| {
                        parse_u32(w).ok_or_else(|| {
                            io_err(format!("map line {line_no}: bad jtcopy offset `{w}`"))
                        })
                    })
                    .collect::<io::Result<_>>()?;
                if words.len() < 3 {
                    return Err(io_err(format!(
                        "map line {line_no}: jtcopy needs <brx> <copy> and at least one target"
                    )));
                }
                if let Some(w) = words.iter().find(|w| !w.is_multiple_of(16)) {
                    return Err(io_err(format!(
                        "map line {line_no}: jtcopy offset {w:#x} is not 16-byte aligned"
                    )));
                }
                if words[0] >= orig_len {
                    return Err(io_err(format!(
                        "map line {line_no}: jtcopy BRX {:#x} is past the original body ({orig_len:#x})",
                        words[0]
                    )));
                }
                if let Some(w) = words[1..].iter().find(|&&w| w as usize >= bin.len()) {
                    return Err(io_err(format!(
                        "map line {line_no}: jtcopy offset {w:#x} is past the new body ({:#x})",
                        bin.len()
                    )));
                }
                tables.copies.push(TableCopy {
                    brx: words[0],
                    copy: words[1],
                    targets: words[2..].to_vec(),
                });
            }
            "jtrun" => {
                // jtrun <brx> <offset>: the input BRX reads the run at byte
                // <offset> of the input .nv.constant2.<kernel>
                let brx = it.next().and_then(parse_u32);
                let offset = it.next().and_then(parse_u32);
                let (Some(brx), Some(offset), None) = (brx, offset, it.next()) else {
                    return Err(io_err(format!(
                        "map line {line_no}: jtrun needs exactly <brx> <offset>"
                    )));
                };
                tables.runs.push(TableRun { brx, offset });
            }
            _ => instr_lines.push((line_no, line)),
        }
    }
    if instr_lines.len() != n {
        return Err(io_err(format!(
            "map has {} instruction entries but body has {n} instructions",
            instr_lines.len()
        )));
    }
    let mut instrs = Vec::with_capacity(n);
    let mut seen = HashSet::new();
    for (i, (line_no, line)) in instr_lines.iter().enumerate() {
        let bytes = bin[i * 16..i * 16 + 16].to_vec();
        let mut it = line.split_whitespace();
        let Some(tok) = it.next() else {
            return Err(io_err(format!("map line {line_no}: empty instruction entry")));
        };
        if tok == "new" {
            let mut register = Vec::new();
            let mut register_seen = HashMap::new();
            let mut copy_of = None;
            for attr in it {
                // COPYOF=<offset>: a verbatim copy of that original row (Instruction::copy_of)
                if let Some(of) = attr.strip_prefix("COPYOF=") {
                    let of = parse_u32(of).ok_or_else(|| {
                        io_err(format!("map line {line_no}: bad copy origin `{attr}`"))
                    })?;
                    if !of.is_multiple_of(16) || of >= orig_len {
                        return Err(io_err(format!(
                            "map line {line_no}: copy origin {of:#x} is no instruction of the \
                             original body ({orig_len:#x} bytes)"
                        )));
                    }
                    if copy_of.replace(of).is_some() {
                        return Err(io_err(format!(
                            "map line {line_no}: more than one COPYOF"
                        )));
                    }
                    continue;
                }
                let value = attr_by_name(attr).ok_or_else(|| {
                    io_err(format!(
                        "map line {line_no}: unknown offset-list attribute `{attr}`"
                    ))
                })?;
                if let Some(prev) = register_seen.insert(value, attr) {
                    return Err(io_err(format!(
                        "map line {line_no}: duplicate offset-list attribute `{attr}` \
                         (already specified as `{prev}`)"
                    )));
                }
                register.push(value);
            }
            instrs.push(Instruction {
                bytes,
                origin: None,
                register,
                copy_of,
            });
        } else {
            if let Some(extra) = it.next() {
                return Err(io_err(format!(
                    "map line {line_no}: moved instruction origin cannot have extra token `{extra}`"
                )));
            }
            let origin = parse_u32(tok)
                .ok_or_else(|| io_err(format!("map line {line_no}: bad origin `{tok}`")))?;
            if !origin.is_multiple_of(16) {
                return Err(io_err(format!(
                    "map line {line_no}: origin {origin:#x} is not 16-byte aligned"
                )));
            }
            if origin >= orig_len {
                return Err(io_err(format!(
                    "map line {line_no}: origin {origin:#x} is past the original body ({orig_len:#x})"
                )));
            }
            if !seen.insert(origin) {
                return Err(io_err(format!(
                    "map line {line_no}: duplicate origin {origin:#x}"
                )));
            }
            instrs.push(Instruction::moved(bytes, origin));
        }
    }
    Ok((instrs, res, tables))
}

fn parse_map_u32<'a>(
    line_no: usize,
    key: &str,
    it: &mut impl Iterator<Item = &'a str>,
) -> io::Result<u32> {
    let value = parse_map_value(line_no, key, it)?;
    parse_u32(value).ok_or_else(|| io_err(format!("map line {line_no}: bad {key} value `{value}`")))
}

fn parse_map_u64<'a>(
    line_no: usize,
    key: &str,
    it: &mut impl Iterator<Item = &'a str>,
) -> io::Result<u64> {
    let value = parse_map_value(line_no, key, it)?;
    parse_u64(value).ok_or_else(|| io_err(format!("map line {line_no}: bad {key} value `{value}`")))
}

fn parse_map_value<'a>(
    line_no: usize,
    key: &str,
    it: &mut impl Iterator<Item = &'a str>,
) -> io::Result<&'a str> {
    let value = it
        .next()
        .ok_or_else(|| io_err(format!("map line {line_no}: {key} needs a value")))?;
    if let Some(extra) = it.next() {
        return Err(io_err(format!(
            "map line {line_no}: {key} has unexpected extra token `{extra}`"
        )));
    }
    Ok(value)
}

fn parse_u32(s: &str) -> Option<u32> {
    if let Some(h) = s.strip_prefix("0x") {
        u32::from_str_radix(h, 16).ok()
    } else {
        s.parse().ok()
    }
}

fn parse_u64(s: &str) -> Option<u64> {
    if let Some(h) = s.strip_prefix("0x") {
        u64::from_str_radix(h, 16).ok()
    } else {
        s.parse().ok()
    }
}
