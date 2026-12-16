// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! Composing global `.nv.info` and per-kernel `.nv.info.<kernel>`.

use std::collections::BTreeMap;
use std::io;

use crate::cubin::{opcode, FRAME_SIZE_MAX};
use crate::elf;
use crate::nvinfo::{self, attr, EiFmt, Entry, IndirectBranch, Namespace, OffsetLayout};

use super::err;
use super::plan::{Input, Origin, Plan};
use super::spec::Report;
use super::symbols::Symbols;

/// The global `.nv.info` attributes nvcc keys by function: `(symbol index, value)` records. The
/// sm_100a fixtures hold REGCOUNT, FRAME_SIZE and MIN_STACK_SIZE; MAX_STACK_SIZE and
/// CRS_STACK_SIZE are the same shape (`frame-grow` writes the first). Any other attribute is
/// refused, because which function it names is not known.
fn is_keyed(a: u8) -> bool {
    matches!(
        a,
        attr::REGCOUNT
            | attr::FRAME_SIZE
            | attr::MIN_STACK_SIZE
            | attr::MAX_STACK_SIZE
            | attr::CRS_STACK_SIZE
    )
}

/// Every global record's `(symbol, value)`, refusing a record compose cannot key.
fn keyed_records(input: &Input) -> io::Result<Vec<(u8, u32, u32)>> {
    input
        .global
        .iter()
        .map(|e| {
            let v = e.u32_list();
            if !is_keyed(e.attr) || e.fmt != EiFmt::Sval || e.payload.len() != 8 {
                return Err(err(format!(
                    "{}'s global .nv.info holds {} ({:#04x}, {} bytes), which compose does not \
                     know how to key by function",
                    input.what,
                    nvinfo::attr_name(Namespace::Info, e.attr),
                    e.attr,
                    e.payload.len()
                )));
            }
            Ok((e.attr, v[0], v[1]))
        })
        .collect()
}

pub(super) fn keyed(a: u8, sym: u32, value: u32) -> Entry {
    let mut e = Entry {
        fmt: EiFmt::Sval,
        attr: a,
        payload: Vec::new(),
    };
    e.set_u32_list(&[sym, value]);
    e
}

pub(super) fn compose_global_info(
    plan: &Plan,
    syms: &Symbols,
    report: &mut Report,
) -> io::Result<Vec<Entry>> {
    let shell = &plan.shell;
    if shell.cb.elf.find_section(".nv.info").is_none() {
        return Err(err("the shell has no global .nv.info"));
    }
    let mut out = Vec::new();
    for (e, (_, sym, _)) in shell.global.iter().zip(keyed_records(shell)?) {
        let s = sym as usize;
        if syms.dropped.get(s) == Some(&true) || syms.replaced.contains(&s) {
            continue;
        }
        out.push(e.clone());
    }

    // a copied function inherits its source function's records
    for (pi, (p, origin)) in plan.pieces().enumerate() {
        let Origin::Source(si) = origin else { continue };
        let src = &plan.sources[si];
        report.source_regcount = report.source_regcount.max(src.k.regcount);
        let shared = src
            .cb
            .elf
            .find_section(&format!(".nv.shared.{}", src.k.name))
            .map_or(0, |i| src.cb.elf.sections[i].header.sh_size);
        report.source_shared = report.source_shared.max(shared);
        let records = keyed_records(src)?;
        let Some(name) = &p.source_symbol else {
            continue;
        };
        let ss = src
            .symbol_index(name)
            .ok_or_else(|| err(format!("piece {pi}: {} has no symbol `{name}`", src.what)))?;
        let s = &src.symbols[ss];
        if s.st_shndx as usize != src.k.text_section || s.sym_type() != elf::STT_FUNC {
            return Err(err(format!(
                "piece {pi}: `{name}` is not a function in {}'s text",
                src.what
            )));
        }
        let run = plan.run(pi);
        let last = run
            .last()
            .copied()
            .ok_or_else(|| err(format!("piece {pi}: empty piece run")))?;
        let end = last.offset as u64 + last.len as u64;
        if s.st_value != p.offset as u64 || s.st_value.checked_add(s.st_size).is_none_or(|e| e > end) {
            return Err(err(format!(
                "piece {pi}: `{name}` ({:#x}+{:#x}) does not start the range {:#x}..{end:#x} \
                 of its piece and the pieces that continue it, so its records would describe \
                 other code",
                s.st_value,
                s.st_size,
                p.offset,
            )));
        }
        let to = syms
            .of_piece
            .get(pi)
            .copied()
            .flatten()
            .ok_or_else(|| err(format!("piece {pi}: a copied piece must name a symbol")))?
            as u32;
        for (a, sym, value) in records {
            if sym as usize == ss {
                out.push(keyed(a, to, value));
            }
        }
    }
    report.shared = shell
        .cb
        .elf
        .find_section(&format!(".nv.shared.{}", shell.k.name))
        .map_or(0, |i| shell.cb.elf.sections[i].header.sh_size);

    // a new piece's function has the frame the spec gives it (a placeholder's record is replaced)
    for (pi, p) in plan.spec.pieces.iter().enumerate() {
        let Some(f) = p.frame else { continue };
        if f > FRAME_SIZE_MAX {
            return Err(err(format!(
                "piece {pi}: a frame of {f} bytes is past the {FRAME_SIZE_MAX} bytes of local \
                 memory a thread may have"
            )));
        }
        let to = syms
            .of_piece
            .get(pi)
            .copied()
            .flatten()
            .ok_or_else(|| err(format!("piece {pi}: a piece with a frame must name a symbol")))?
            as u32;
        match out
            .iter_mut()
            .find(|e| e.attr == attr::FRAME_SIZE && e.u32_list().first().copied() == Some(to))
        {
            Some(e) => e.set_u32_list(&[to, f]),
            None => out.push(keyed(attr::FRAME_SIZE, to, f)),
        }
    }

    // the kernel's stack, as the composer computed it
    let ks = shell.k.sym_index as u32;
    let current = |out: &[Entry], a: u8| -> Option<u32> {
        out.iter()
            .filter(|e| e.attr == a)
            .map(|e| e.u32_list())
            .find(|v| v.first().copied() == Some(ks))
            .and_then(|v| v.get(1).copied())
    };
    let stack = plan.spec.stack.clone().unwrap_or_default();
    for (a, value) in [
        (attr::FRAME_SIZE, stack.frame),
        (attr::MIN_STACK_SIZE, stack.min),
        (attr::MAX_STACK_SIZE, stack.max),
    ] {
        let Some(v) = value else { continue };
        if v > FRAME_SIZE_MAX {
            return Err(err(format!(
                "stack: {} of {v} bytes is past the {FRAME_SIZE_MAX} bytes of local memory a \
                 thread may have",
                nvinfo::attr_name(Namespace::Info, a)
            )));
        }
        match out
            .iter_mut()
            .find(|e| e.attr == a && e.u32_list().first().copied() == Some(ks))
        {
            Some(e) => e.set_u32_list(&[ks, v]),
            None => out.push(keyed(a, ks, v)),
        }
    }
    report.frame_size = current(&out, attr::FRAME_SIZE);
    report.min_stack_size = current(&out, attr::MIN_STACK_SIZE);
    report.max_stack_size = current(&out, attr::MAX_STACK_SIZE);
    if let (Some(f), Some(m)) = (report.frame_size, report.min_stack_size) {
        if f > m {
            return Err(err(format!(
                "stack: the frame ({f}) is larger than the declared stack ({m}), which ptxas \
                 writes as the frame plus the deepest callee's stack"
            )));
        }
    }
    if let (Some(m), Some(x)) = (report.min_stack_size, report.max_stack_size) {
        if m > x {
            return Err(err(format!(
                "stack: the declared stack ({m}) is larger than the max stack ({x})"
            )));
        }
    }
    // the kernel calls a new piece with R1 already down by the kernel's frame
    let deepest = plan.spec.pieces.iter().filter_map(|p| p.frame).max();
    if let Some(d) = deepest.filter(|&d| d > 0) {
        let Some(m) = report.min_stack_size else {
            return Err(err(format!(
                "stack: a new piece's function has a frame of {d} bytes, but no input declares \
                 the composed kernel's stack (MIN_STACK_SIZE); give the spec's `stack`"
            )));
        };
        let need = report.frame_size.unwrap_or(0) as u64 + d as u64;
        if need > m as u64 {
            return Err(err(format!(
                "stack: the declared stack ({m}) is smaller than the kernel's frame plus the \
                 largest piece frame ({need})"
            )));
        }
    }
    Ok(out)
}

/// How a kernel-level attribute of the composed kernel is merged from the shell's and each source
/// kernel's `.nv.info.<kernel>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Merge {
    /// The largest value: the composed kernel holds every piece's code, so it needs the most any
    /// piece needs.
    Max,
    /// The bitwise OR (for a record with no value, being present): a flag or mask that any piece
    /// needs, the composed kernel needs.
    Union,
    /// A source that has the record must hold exactly the shell's.
    Agree,
    /// A version: the composed kernel takes a value at least every piece's in each byte (which
    /// byte is the major one is not measured), and two values not ordered that way refuse.
    Version,
    /// The shell's record; a source's is ignored.
    Shell,
}

/// The merge rule of each kernel-level attribute, from what nvcc 13.5 writes for sm_100a (the
/// compose fixtures and probe kernels for clusters, setmaxnreg, tcgen05, printf, grid sync,
/// recursion and grid constants). An attribute with no rule refuses: a guess could make the driver
/// mis-size or mis-patch the kernel.
fn merge_rule(a: u8) -> Option<Merge> {
    use attr::*;
    match a {
        // Counts of resources the code uses. NUM_MBARRIERS and NUM_BARRIERS take the maximum,
        // not the sum, because composed bodies share one shared-memory base and barrier ids.
        // MAXREG_COUNT is the register limit a piece was compiled under. VRC_CTA_INIT_COUNT is 0,
        // or 0x80 with any tcgen05 allocation (32 to 512 columns, one or two CTAs).
        NUM_MBARRIERS
        | NUM_BARRIERS
        | MAXREG_COUNT
        | CRS_STACK_SIZE
        | VRC_CTA_INIT_COUNT
        | MIN_PER_CTA_MEMORY_SIZE => Some(Merge::Max),
        // Workaround flags the driver acts on, masks of what the code uses, and every *_USED flag.
        SW_WAR
        | NVSAL_SW_WAR
        | SW1850030_WAR
        | SW2393858_WAR
        | SW2861232_WAR
        | SPARSE_MMA_MASK
        | REG_RECONFIG
        | TCGEN05_1CTA_USED
        | TCGEN05_2CTA_USED
        | RESERVED_SMEM_USED
        | PREEXIT_USED
        | CTAIDZ_USED
        | WMMA_USED
        | ISTYPEP_USED
        | SUQ_USED
        | CLUSTER_LAUNCH_CONTROL_USED => Some(Merge::Union),
        // One toolchain and one language. AT_ENTRY_FRAGMENTS (6 with 1-CTA tcgen05, 7 with 2-CTA)
        // describes what the kernel entry sets up, which is the shell's, so a source that needs it
        // must find the same value there.
        CUDA_API_VERSION | LANGUAGE | AT_ENTRY_FRAGMENTS => Some(Merge::Agree),
        // The Mercury ISA the kernel's whole call tree needs: nvcc 13.5 writes [05, 01] for sm_100a
        // when the kernel or a function it calls reads %locality_domain_id, else [01, 01]. The
        // composed kernel holds every piece's code, so it needs the newest.
        MERCURY_ISA_VERSION => Some(Merge::Version),
        // The shell's launch configuration and parameters. A source's are its own kernel's, and
        // a copied function reads none of them (SASS_COMPOSE.md section 3). EXTERNS too: an
        // extern a copied range calls shows as a relocation into it, which is refused.
        MAX_THREADS | REQNTID | CTA_PER_CLUSTER | EXPLICIT_CLUSTER | MAX_CLUSTER_RANK
        | BLOCKS_ARE_CLUSTERS | KPARAM_INFO | KPARAM_INFO_V2 | PARAM_CBANK | CBANK_PARAM_SIZE
        | CBANK_PARAM_OFFSETS | SMEM_PARAM_OFFSETS | SMEM_PARAM_SIZE | EXTERNS => {
            Some(Merge::Shell)
        }
        _ => None,
    }
}

/// The offset-bearing records one input contributes, per attribute: the words of each strided
/// record (its offset already moved), the jump-table records, and the cooperative-group masks
/// that pair with its COOP_GROUP_INSTR_OFFSETS words.
#[derive(Default)]
struct Moved {
    strided: BTreeMap<u8, Vec<u32>>,
    branches: Vec<IndirectBranch>,
    coop_masks: Option<Vec<u32>>,
}

/// Take `input`'s offset-bearing records whose instruction `map` places in the composed text,
/// moved there (a source piece maps only its range; the shell's unmapped records go with their
/// dropped code). Each taken record must name the same instruction (opcode) in the composed text.
/// A jump-table record is taken whole or refused: its branch and every target land, or none does.
fn take_records(
    input: &Input,
    map: &dyn Fn(u32) -> Option<u32>,
    text: &[u8],
    what: &str,
) -> io::Result<Moved> {
    let mut out = Moved::default();
    let same_instruction = |old: u32, new: u32, name: &str| -> io::Result<()> {
        let o = input.text().get(old as usize..old as usize + 16);
        let n = text.get(new as usize..new as usize + 16);
        match (o, n) {
            (Some(o), Some(n)) if opcode(o) == opcode(n) => Ok(()),
            _ => Err(err(format!(
                "{what}: {name} names the instruction at {old:#x}, but the composed row at \
                 {new:#x} has another opcode; the piece's offset or the text is wrong"
            ))),
        }
    };
    let masks: Vec<&Entry> = input
        .info
        .iter()
        .filter(|e| e.attr == attr::COOP_GROUP_MASK_REGIDS)
        .collect();
    let coops: Vec<&Entry> = input
        .info
        .iter()
        .filter(|e| e.attr == attr::COOP_GROUP_INSTR_OFFSETS)
        .collect();
    let mask_words = if masks.is_empty() {
        None
    } else {
        let words: Vec<u32> = masks[0].u32_list();
        let offsets: usize = coops.iter().map(|e| e.payload.len() / 4).sum();
        if masks.len() != 1 || coops.len() != 1 || words.len() != offsets {
            return Err(err(format!(
                "{what}: EIATTR_COOP_GROUP_MASK_REGIDS ({} words in {} entries) does not pair up \
                 with EIATTR_COOP_GROUP_INSTR_OFFSETS ({offsets} offsets in {} entries)",
                words.len(),
                masks.len(),
                coops.len()
            )));
        }
        Some(words)
    };
    for e in &input.info {
        let name = nvinfo::attr_name(Namespace::Info, e.attr);
        match nvinfo::offset_layout(e.attr) {
            OffsetLayout::None => {}
            OffsetLayout::Strided { stride, word } => {
                if e.attr == attr::JUMPTABLE_RELOCS {
                    return Err(err(format!(
                        "{what} carries EIATTR_JUMPTABLE_RELOCS: its jump table is relocated at \
                         load, which compose does not model"
                    )));
                }
                if e.payload.len() % (4 * stride) != 0 {
                    return Err(err(format!(
                        "{what}: {name} holds {} bytes, not whole {stride}-word records",
                        e.payload.len()
                    )));
                }
                let words = e.u32_list();
                let taken = out.strided.entry(e.attr).or_default();
                for (ri, rec) in words.chunks(stride).enumerate() {
                    let Some(&old_off) = rec.get(word) else {
                        continue;
                    };
                    let Some(n) = map(old_off) else { continue };
                    same_instruction(old_off, n, name)?;
                    let moved = rec
                        .iter()
                        .enumerate()
                        .map(|(j, &w)| if j == word { n } else { w });
                    taken.extend(moved);
                    if e.attr == attr::COOP_GROUP_INSTR_OFFSETS {
                        if let Some(m) = &mask_words {
                            if let Some(&mask) = m.get(ri) {
                                out.coop_masks.get_or_insert_with(Vec::new).push(mask);
                            }
                        }
                    }
                }
            }
            OffsetLayout::IndirectBranchTargets => {
                let records = nvinfo::try_parse_indirect_branch_targets(&e.payload)
                    .map_err(|r| err(format!("{what}: {r}")))?;
                for b in records {
                    let nb = map(b.branch_offset);
                    let nt: Vec<Option<u32>> = b.targets.iter().map(|&t| map(t)).collect();
                    match nb {
                        Some(nb) if nt.iter().all(Option::is_some) => {
                            same_instruction(b.branch_offset, nb, name)?;
                            out.branches.push(IndirectBranch {
                                branch_offset: nb,
                                reserved: b.reserved,
                                targets: nt.into_iter().flatten().collect(),
                            });
                        }
                        None if nt.iter().all(Option::is_none) => {}
                        _ => {
                            return Err(err(format!(
                                "{what}: the indirect branch at {:#x} and its targets {} do not \
                                 all land in the composed text together; a jump table moves \
                                 with its branch",
                                b.branch_offset,
                                b.targets
                                    .iter()
                                    .map(|t| format!("{t:#x}"))
                                    .collect::<Vec<_>>()
                                    .join(" ")
                            )))
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// A record's values for the Max and Union rules: none (NVAL), the 16-bit value (BVAL, HVAL), or
/// its 32-bit words (SVAL).
fn values(e: &Entry) -> Option<Vec<u32>> {
    match e.fmt {
        EiFmt::Nval => Some(Vec::new()),
        EiFmt::Bval | EiFmt::Hval => Some(vec![e.h_value() as u32]),
        EiFmt::Sval if e.payload.len().is_multiple_of(4) => Some(e.u32_list()),
        EiFmt::Sval => None,
    }
}

fn with_values(e: &Entry, v: &[u32]) -> Entry {
    let mut out = e.clone();
    match e.fmt {
        EiFmt::Nval => {}
        EiFmt::Bval | EiFmt::Hval => {
            out.payload = (v.first().copied().unwrap_or(0) as u16)
                .to_le_bytes()
                .to_vec();
        }
        EiFmt::Sval => out.set_u32_list(v),
    }
    out
}

/// Merge `src`'s record `e` into the composed kernel's merged records.
fn merge_record(
    merged: &mut BTreeMap<u8, Entry>,
    e: &Entry,
    rule: Merge,
    what: &str,
) -> io::Result<()> {
    if rule == Merge::Shell {
        return Ok(());
    }
    let name = nvinfo::attr_name(Namespace::Info, e.attr);
    let Some(have) = merged.get(&e.attr) else {
        return match rule {
            Merge::Agree => Err(err(format!(
                "{what} has {name} ({:#04x}) = {:02x?}, which the shell does not have; it must \
                 agree with the shell's",
                e.attr, e.payload
            ))),
            _ => {
                merged.insert(e.attr, e.clone());
                Ok(())
            }
        };
    };
    if have.fmt != e.fmt {
        return Err(err(format!(
            "{what} has {name} in format {}, the shell in {}",
            e.fmt.name(),
            have.fmt.name()
        )));
    }
    let combined = match rule {
        Merge::Shell => unreachable!("handled above"),
        Merge::Version => {
            let at_least = |a: &Entry, b: &Entry| {
                a.payload.len() == b.payload.len()
                    && a.payload.iter().zip(&b.payload).all(|(x, y)| x >= y)
            };
            if at_least(have, e) {
                return Ok(());
            }
            if !at_least(e, have) {
                return Err(err(format!(
                    "{what} has {name} ({:#04x}) = {:02x?}, the shell (with the sources before \
                     it) {:02x?}; neither is at least the other in both bytes, so which is the \
                     newer is unknown",
                    e.attr, e.payload, have.payload
                )));
            }
            e.clone()
        }
        Merge::Agree if have == e => return Ok(()),
        Merge::Agree => {
            return Err(err(format!(
                "{what} has {name} ({:#04x}) = {:02x?}, the shell {:02x?}; it must agree",
                e.attr, e.payload, have.payload
            )))
        }
        Merge::Max | Merge::Union => {
            let (Some(a), Some(b)) = (values(have), values(e)) else {
                return Err(err(format!("{what}: {name} is not whole 32-bit words")));
            };
            if a.len() != b.len() || (rule == Merge::Max && a.len() > 1) {
                return Err(err(format!(
                    "{what} has {name} with {} values, the shell with {}; compose merges one value \
                     (or same-length masks)",
                    b.len(),
                    a.len()
                )));
            }
            let v: Vec<u32> = a
                .iter()
                .zip(&b)
                .map(|(&x, &y)| if rule == Merge::Max { x.max(y) } else { x | y })
                .collect();
            with_values(have, &v)
        }
    };
    merged.insert(e.attr, combined);
    Ok(())
}

pub(super) fn compose_kernel_info(plan: &Plan, report: &mut Report) -> io::Result<Vec<Entry>> {
    let shell = &plan.shell;
    // the kernel-level attributes, starting from the shell's
    let mut merged: BTreeMap<u8, Entry> = BTreeMap::new();
    let check_rules = |input: &Input| -> io::Result<()> {
        let mut seen = Vec::new();
        for e in &input.info {
            if nvinfo::offset_layout(e.attr) != OffsetLayout::None
                || e.attr == attr::COOP_GROUP_MASK_REGIDS
            {
                continue;
            }
            match merge_rule(e.attr) {
                None => {
                    return Err(err(format!(
                        "{} has kernel attribute {} ({:#04x}, {} bytes), which compose has no \
                         merge rule for",
                        input.what,
                        nvinfo::attr_name(Namespace::Info, e.attr),
                        e.attr,
                        e.payload.len()
                    )))
                }
                Some(Merge::Shell) => {}
                Some(_) if seen.contains(&e.attr) => {
                    return Err(err(format!(
                        "{} has {} more than once",
                        input.what,
                        nvinfo::attr_name(Namespace::Info, e.attr)
                    )))
                }
                Some(_) => seen.push(e.attr),
            }
        }
        Ok(())
    };
    check_rules(shell)?;
    for e in &shell.info {
        if matches!(merge_rule(e.attr), Some(r) if r != Merge::Shell) {
            merged.insert(e.attr, e.clone());
        }
    }
    for src in &plan.sources {
        check_rules(src)?;
        for e in &src.info {
            if let Some(rule) = merge_rule(e.attr) {
                merge_record(&mut merged, e, rule, &src.what)?;
            }
        }
    }

    // the offset-bearing records: the shell's kept ones, then each piece's
    let mut moved: Vec<Moved> = vec![take_records(
        shell,
        &|o| plan.shell_map(o),
        &plan.text,
        "the shell",
    )?];
    for (i, (p, origin)) in plan.pieces().enumerate() {
        if let (Origin::Source(s), None) = (origin, &p.continues) {
            let what = format!("piece {i} ({})", plan.sources[s].what);
            moved.push(take_records(
                &plan.sources[s],
                &|o| plan.run_map(i, o),
                &plan.text,
                &what,
            )?);
        }
    }
    let mut lists: BTreeMap<u8, Vec<u32>> = BTreeMap::new();
    let mut branches: Vec<IndirectBranch> = Vec::new();
    let mut masks: Option<Vec<u32>> = None;
    let mut unmasked = 0usize;
    for m in moved {
        let coop = m
            .strided
            .get(&attr::COOP_GROUP_INSTR_OFFSETS)
            .map_or(0, Vec::len);
        match (&m.coop_masks, coop) {
            (_, 0) => {}
            (Some(w), _) => masks.get_or_insert_with(Vec::new).extend(w),
            (None, n) => unmasked += n,
        }
        for (a, words) in m.strided {
            lists.entry(a).or_default().extend(words);
        }
        branches.extend(m.branches);
    }
    if masks.is_some() && unmasked > 0 {
        return Err(err(format!(
            "{unmasked} cooperative-group instruction(s) come from an input with no \
             EIATTR_COOP_GROUP_MASK_REGIDS, and others from one with it, so their mask words are \
             unknown"
        )));
    }
    lists.retain(|_, v| !v.is_empty());

    // the output: the shell's entries in their order, then what only sources have
    let offset_entry = |a: u8, lists: &BTreeMap<u8, Vec<u32>>, branches: &[IndirectBranch]| {
        let mut e = Entry {
            fmt: EiFmt::Sval,
            attr: a,
            payload: Vec::new(),
        };
        if a == attr::INDIRECT_BRANCH_TARGETS {
            e.payload = nvinfo::encode_indirect_branch_targets(branches);
        } else if a == attr::COOP_GROUP_MASK_REGIDS {
            e.set_u32_list(masks.as_deref().unwrap_or(&[]));
        } else {
            e.set_u32_list(lists.get(&a).map_or(&[][..], Vec::as_slice));
        }
        e
    };
    let mut out: Vec<Entry> = Vec::new();
    let mut written: Vec<u8> = Vec::new();
    for e in &shell.info {
        let offsetish = nvinfo::offset_layout(e.attr) != OffsetLayout::None
            || e.attr == attr::COOP_GROUP_MASK_REGIDS;
        if offsetish {
            if !written.contains(&e.attr) {
                written.push(e.attr);
                out.push(offset_entry(e.attr, &lists, &branches));
            }
        } else if merge_rule(e.attr) == Some(Merge::Shell) {
            out.push(e.clone());
        } else if !written.contains(&e.attr) {
            written.push(e.attr);
            let entry = merged.get(&e.attr).cloned().ok_or_else(|| {
                err(format!("missing merged attribute {:#04x}", e.attr))
            })?;
            out.push(entry);
        }
    }
    for (a, e) in &merged {
        if !written.contains(a) {
            written.push(*a);
            out.push(e.clone());
        }
    }
    let mut extra: Vec<u8> = lists.keys().copied().collect();
    if !branches.is_empty() {
        extra.push(attr::INDIRECT_BRANCH_TARGETS);
    }
    if masks.is_some() {
        extra.push(attr::COOP_GROUP_MASK_REGIDS);
    }
    for a in extra {
        if !written.contains(&a) {
            written.push(a);
            out.push(offset_entry(a, &lists, &branches));
        }
    }
    // an offset list left empty goes
    out.retain(|e| {
        let offsetish = nvinfo::offset_layout(e.attr) != OffsetLayout::None
            || e.attr == attr::COOP_GROUP_MASK_REGIDS;
        !(offsetish && e.payload.is_empty())
    });
    let too_long = |e: &&Entry| e.fmt == EiFmt::Sval && e.payload.len() > u16::MAX as usize;
    if let Some(e) = out.iter().find(too_long) {
        return Err(err(format!(
            "{} would hold {} bytes, past the 65535 a .nv.info record can hold",
            nvinfo::attr_name(Namespace::Info, e.attr),
            e.payload.len()
        )));
    }
    for (a, words) in &lists {
        if let OffsetLayout::Strided { stride, .. } = nvinfo::offset_layout(*a) {
            report
                .records
                .insert(nvinfo::attr_name(Namespace::Info, *a), words.len() / stride);
        }
    }
    if !branches.is_empty() {
        report.records.insert(
            nvinfo::attr_name(Namespace::Info, attr::INDIRECT_BRANCH_TARGETS),
            branches.len(),
        );
    }
    Ok(out)
}
