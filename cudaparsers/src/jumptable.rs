// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! The indirect-branch jump table: decode a `BRX`/`BRXU` immediate, and
//! regenerate `.nv.constant2.<kernel>` after an edit moves a branch and its
//! targets by different amounts.
//!
//! A `switch` lowers to `LDC Rt, c[0x2][Ri]` (or `LDCU`) then `BRX Rt imm`.
//! The branch goes to `next_pc + imm + entry`, where `entry` is the loaded
//! table word, sign-extended. ptxas writes `imm = -(pc + 16)`, so its entries
//! read as function-relative target offsets. For one
//! `EIATTR_INDIRECT_BRANCH_TARGETS` record (branch `b`, targets `t_k` in record
//! order) the table holds the contiguous `u32` run
//!
//! ```text
//! e_k = t_k - (b + 16) - imm
//! ```
//!
//! After an edit moves the branch to `b'` and the targets to `t'_k`, the run
//! becomes `e'_k = t'_k - (b' + 16) - imm'`, with `imm'` read from the new
//! body. The modifier never re-encodes the `BRX` word itself. A uniform move
//! gives `e'_k == e_k`, so the table is left byte-identical.
//!
//! A duplicated body (ktime's dual copy) can give each copied `BRX` its own
//! run ([`TableCopy`], a `.map`'s `jtcopy` line): the section is doubled,
//! the copy's run sits at the original run's offset plus `S` (the input
//! section size rounded up to [`copy_alignment`]), and the copy's words are
//! the same formula over the copy's branch, targets and immediate. A run the
//! section holds more than once can be named ([`TableRun`], `jtrun`), which
//! is how a later edit of a doubled table tells the two halves apart.

use std::collections::{HashMap, HashSet};

use crate::cubin::{Cubin, KernelInfo, INSTR_BYTES};
use crate::elf;
use crate::nvinfo;

/// `BRX` opcode (bits 0..12); bit 91 is 0.
pub const BRX_OPCODE: u32 = 0x949;
/// `BRXU` opcode (bits 0..12); bit 91 is 1.
pub const BRXU_OPCODE: u32 = 0x958;

/// BRX/BRXU immediate layouts from sass-isa BRX_0949/BRXU_1958 operand 2
/// (bits, signed, branch_target.scale=4), verified by nvdisasm on imm_layout arches
/// with displacements ±0x10 through ±0x123456789a0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ImmLayout {
    /// Turing, Ampere, Ada: bits [34, 82) hold `imm / 4`, a signed 48-bit
    /// value. Bits [16, 24) are not part of the instruction there, so a word
    /// with any of them set is refused rather than guessed at.
    Bits34,
    /// Hopper, Blackwell: bits [16, 24) hold the low 8 bits of `imm / 4` and
    /// bits [34, 82) the high 48, a signed 56-bit value.
    Bits16And34,
}

/// The verified immediate layout of `sm`, or `None` for an arch nobody
/// checked. Add an arch only after its schema and nvdisasm agree.
fn imm_layout(sm: u32) -> Option<ImmLayout> {
    match sm {
        75 | 80 | 86 | 89 => Some(ImmLayout::Bits34),
        90 | 100 | 103 | 110 | 120 | 121 => Some(ImmLayout::Bits16And34),
        _ => None,
    }
}

/// The SM whose immediate layout decodes the `BRX`/`BRXU` words of `cb`, or why none does: `cb`'s
/// ELF ABI version is 1 to 7, which CUDA 12 and older write. Before the reported case the SM of such a cubin
/// read as a small number with no layout, so an edit that moved an indirect branch relative to its
/// targets or changed its word was refused, as were `jtrun` and `jtcopy` lines, and an edit that
/// did neither passed with its tables left alone. No CUDA 12 jump table has been checked through
/// the regeneration or the copy, so it stays that way, with a refusal that names the version.
fn table_sm(cb: &Cubin) -> std::result::Result<u32, String> {
    match cb.elf.header.legacy_abi_version() {
        Some(abiver) => Err(format!(
            "the cubin's ELF ABI version is {abiver}, which CUDA 12 and older write, and the jump \
             tables of CUDA 12 cubins are not rewritten or copied (#6444)"
        )),
        None => Ok(cb.sm_arch()),
    }
}

/// Signed BRX/BRXU byte displacement, or None for another opcode/bit 91,
/// unverified architecture, or set unused bits.
pub fn brx_imm(word: &[u8], sm: u32) -> Option<i64> {
    let bytes: [u8; 16] = word.try_into().ok()?;
    let w = u128::from_le_bytes(bytes);
    match ((w & 0xfff) as u32, (w >> 91) & 1) {
        (BRX_OPCODE, 0) | (BRXU_OPCODE, 1) => {}
        _ => return None,
    }
    let high = (w >> 34) & ((1u128 << 48) - 1);
    let low = (w >> 16) & 0xff;
    let (field, bits) = match imm_layout(sm)? {
        ImmLayout::Bits34 if low != 0 => return None,
        ImmLayout::Bits34 => (high, 48u32),
        ImmLayout::Bits16And34 => (low | (high << 8), 56u32),
    };
    let shift = 128 - bits;
    let words = ((field << shift) as i128) >> shift;
    // At most 56 bits, times 4: always fits an i64.
    Some((words * 4) as i64)
}

/// One `EIATTR_INDIRECT_BRANCH_TARGETS` record that survived an edit: its
/// offsets in the original body and in the new one.
#[derive(Clone, Debug)]
pub(crate) struct MovedBranch {
    pub old_branch: u32,
    pub old_targets: Vec<u32>,
    pub new_branch: u32,
    pub new_targets: Vec<u32>,
}

impl MovedBranch {
    fn is_uniform(&self) -> bool {
        let db = self.new_branch as i64 - self.old_branch as i64;
        self.old_targets
            .iter()
            .zip(&self.new_targets)
            .all(|(&t, &n)| n as i64 - t as i64 == db)
    }
}

/// A jump-table copy for one copied `BRX`: a `.map`'s
/// `jtcopy <brx> <copy> <target>...` line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableCopy {
    /// The original `BRX`/`BRXU`: its offset in the INPUT body, which is the
    /// branch of one of the input's `EIATTR_INDIRECT_BRANCH_TARGETS` records.
    pub brx: u32,
    /// The copy's `BRX`/`BRXU`: an offset of the NEW body, a `new` row.
    pub copy: u32,
    /// The copy's targets: new-body offsets of `new` rows, in the original
    /// record's order (target `k` of the copy is the copy of target `k`).
    pub targets: Vec<u32>,
}

/// A declared run: the input `BRX` at `brx` (an input-body offset) reads the
/// run that starts at byte `offset` of the input `.nv.constant2.<kernel>`.
/// A `.map`'s `jtrun <brx> <offset>` line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableRun {
    pub brx: u32,
    pub offset: u32,
}

/// The jump-table half of an edit: copies to add, the copy offset the caller
/// assumed, and declared runs. The default declares nothing, and a rewrite
/// with it is exactly the rewrite without it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TableEdit {
    pub copies: Vec<TableCopy>,
    /// The `S` the caller patched into the copy's `LDC` immediates
    /// (`jtcopy-offset`). When given it must equal [`copy_offset`]'s.
    pub copy_offset: Option<u32>,
    pub runs: Vec<TableRun>,
}

impl TableEdit {
    pub fn is_empty(&self) -> bool {
        self.copies.is_empty() && self.copy_offset.is_none() && self.runs.is_empty()
    }
}

/// One copied run, as written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CopiedRun {
    /// The original `BRX` (input body) and the copy `BRX` (new body).
    pub brx: u32,
    pub copy: u32,
    /// Byte offsets of the original run and of the copy's (`run + S`) in the
    /// new section.
    pub run: u32,
    pub copy_run: u32,
    /// The copy's targets (new body) and the words written for them.
    pub targets: Vec<u32>,
    pub entries: Vec<u32>,
}

/// What a jump-table copy did to one kernel: cuda-edit prints it as a
/// `jtcopy@1` line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableCopyReport {
    /// `.nv.constant2.<kernel>`.
    pub section: String,
    /// `S`: what each copied `LDC c[0x2][...]` immediate must add.
    pub offset: u32,
    /// The section's size before and after (`S + bytes_before`).
    pub bytes_before: u32,
    pub bytes_after: u32,
    pub copies: Vec<CopiedRun>,
}

/// The largest constant bank (`c[0x2]` is addressed with a 16-bit offset).
pub const CONSTANT_BANK_BYTES: u32 = 0x1_0000;

/// The largest doubled section a copy may make. A register-indexed
/// `LDC Rt, c[0x2][Ri+imm]` holds `imm` as a SIGNED 16-bit field (nvdisasm
/// prints 0x8000 as `-0x8000`, sm_120a), so a copied `LDC` can add S only
/// while every copied run ends at or below 0x8000.
pub const COPY_REACH_BYTES: u32 = 0x8000;

/// The alignment of the copy offset `S` for a section of alignment
/// `sh_addralign`: at least 16, the widest constant load's (`LDCU.128` on
/// sm_100 and later), so a load the copy half serves keeps the alignment it
/// had in the original half.
pub fn copy_alignment(sh_addralign: u64) -> u32 {
    sh_addralign.clamp(16, 1 << 16) as u32
}

/// Checked alignment helper for `copy_offset`; returns `None` if aligned result overflows `u64`.
pub fn try_copy_offset(size: u64, sh_addralign: u64) -> Option<u64> {
    let a = u64::from(copy_alignment(sh_addralign));
    size.div_ceil(a).checked_mul(a)
}

/// `S` for an input `.nv.constant2.<kernel>` of `size` bytes and alignment
/// `sh_addralign`: `size` rounded up to [`copy_alignment`]. A pure function
/// of the input, so the caller can compute it before the edit.
pub fn copy_offset(size: u64, sh_addralign: u64) -> u64 {
    try_copy_offset(size, sh_addralign).unwrap_or(u64::MAX)
}

/// A record whose `BRX` immediate decoded in both bodies.
struct Decoded<'a> {
    m: &'a MovedBranch,
    old: Vec<u32>,
    new: Vec<u32>,
    rewrite: bool,
}

/// Whether `word` is a `BRX` or `BRXU` (opcode and bit 91), on any arch.
pub(crate) fn is_indirect_branch(word: &[u8]) -> bool {
    let Ok(bytes) = <[u8; 16]>::try_from(word) else {
        return false;
    };
    let w = u128::from_le_bytes(bytes);
    matches!(
        ((w & 0xfff) as u32, (w >> 91) & 1),
        (BRX_OPCODE, 0) | (BRXU_OPCODE, 1)
    )
}

fn word_at(text: &[u8], at: u32) -> Option<&[u8]> {
    let at = at as usize;
    if !at.is_multiple_of(INSTR_BYTES as usize) {
        return None;
    }
    text.get(at..at.checked_add(INSTR_BYTES as usize)?)
}

/// The table entries `t - (b + 16) - imm`, as the 32-bit words the table
/// stores (sign-extended by the kernel), or `None` when one does not fit.
pub(crate) fn entries(branch: u32, targets: &[u32], imm: i64) -> Option<Vec<u32>> {
    targets
        .iter()
        .map(|&t| {
            let e = t as i64 - (branch as i64 + INSTR_BYTES as i64) - imm;
            i32::try_from(e).ok().map(|v| v as u32)
        })
        .collect()
}

fn hex_list(v: &[u32]) -> String {
    v.iter()
        .map(|x| format!("{x:#x}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// The `n` little-endian words of `data` at byte `at` (in range: checked by
/// the caller).
fn words_at(data: &[u8], at: usize, n: usize) -> Vec<u32> {
    data[at..at + 4 * n]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Every 4-byte-aligned offset where `data` holds `run` contiguously.
pub(crate) fn find_runs(data: &[u8], run: &[u32]) -> Vec<usize> {
    let n = run.len() * 4;
    if n == 0 || n > data.len() {
        return Vec::new();
    }
    (0..=data.len() - n)
        .step_by(4)
        .filter(|&p| {
            data[p..p + n]
                .chunks_exact(4)
                .zip(run)
                .all(|(c, &e)| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == e)
        })
        .collect()
}

/// Rewrite .nv.constant2 for moved records against old_text; cb holds the new text.
/// Uniform moves with unchanged immediates leave entries intact. Other runs must
/// be uniquely proven before modification; ambiguity refuses without changing the table.
/// `copies` are new-body offsets of copy BRXs a [`TableEdit`] records (they count as
/// recorded); `declared` maps an input BRX offset to its run, already checked by
/// [`check_runs`]; `alias` is the input's [`table_alias`] (rewriting an aliased table refuses).
pub(crate) fn regenerate(
    cb: &mut Cubin,
    k: &KernelInfo,
    old_text: &[u8],
    moved: &[MovedBranch],
    copies: &HashSet<u32>,
    declared: &HashMap<u32, u32>,
    alias: Option<&str>,
) -> std::result::Result<(), String> {
    let sm = table_sm(cb);
    let new_text = &cb.elf.sections[k.text_section].data;
    // Validate every new indirect branch before the no-rewrite shortcut: an unrecorded
    // BRX may read a table whose targets moved.
    let recorded: HashSet<u32> = moved
        .iter()
        .map(|m| m.new_branch)
        .chain(copies.iter().copied())
        .collect();
    if let Some(at) = (0..new_text.len() / INSTR_BYTES as usize)
        .map(|i| (i * INSTR_BYTES as usize) as u32)
        .find(|&at| {
            word_at(new_text, at).is_some_and(is_indirect_branch) && !recorded.contains(&at)
        })
    {
        return Err(format!(
            "the indirect branch at {at:#x} of the new body has no \
             EIATTR_INDIRECT_BRANCH_TARGETS record, so where its jump table lands is unknown \
             and this edit cannot be proven to keep it in step with its targets"
        ));
    }
    if moved.is_empty() {
        return Ok(());
    }

    // A cubin with no table SM (`table_sm`) decodes no word, so only a branch that keeps its word
    // and moves with its targets passes, and no table changes.
    let imm = |w: &[u8]| sm.as_ref().ok().and_then(|&s| brx_imm(w, s));
    let mut decoded: Vec<Decoded> = Vec::new();
    let mut opaque: Vec<u32> = Vec::new();
    for m in moved {
        if m.old_targets.len() != m.new_targets.len() {
            return Err(format!(
                "indirect branch at {:#x}: {} targets became {}",
                m.old_branch,
                m.old_targets.len(),
                m.new_targets.len()
            ));
        }
        let ow = word_at(old_text, m.old_branch).ok_or_else(|| {
            format!(
                "indirect branch offset {:#x} is not an instruction of the original body",
                m.old_branch
            )
        })?;
        let nw = word_at(new_text, m.new_branch).ok_or_else(|| {
            format!(
                "indirect branch moved to {:#x}, which is not an instruction of the new body",
                m.new_branch
            )
        })?;
        match (imm(ow), imm(nw)) {
            (Some(io), Some(inew)) => {
                let old = entries(m.old_branch, &m.old_targets, io).ok_or_else(|| {
                    format!(
                        "indirect branch at {:#x} (BRX imm {io:#x}): a target lies outside \
                         the 32-bit jump-table range",
                        m.old_branch
                    )
                })?;
                let new = entries(m.new_branch, &m.new_targets, inew).ok_or_else(|| {
                    format!(
                        "indirect branch at {:#x} -> {:#x} (BRX imm {inew:#x}): a new target \
                         lies outside the 32-bit jump-table range",
                        m.old_branch, m.new_branch
                    )
                })?;
                let rewrite = old != new;
                // The kernel widens the loaded word before BRX adds it. ptxas
                // sign-extends, but a table with no negative entry does not
                // show that, so a first negative entry is not trusted.
                let was_signed = old.iter().any(|&e| (e as i32) < 0);
                if rewrite && !was_signed && new.iter().any(|&e| (e as i32) < 0) {
                    return Err(format!(
                        "indirect branch at {:#x} -> {:#x}: the regenerated jump table would \
                         hold a negative entry ({}), and the original holds none, so how the \
                         kernel widens it is unproven",
                        m.old_branch,
                        m.new_branch,
                        hex_list(&new)
                    ));
                }
                decoded.push(Decoded {
                    m,
                    old,
                    new,
                    rewrite,
                });
            }
            _ if ow == nw && m.is_uniform() => opaque.push(m.old_branch),
            _ => {
                let why = match &sm {
                    Ok(sm) => format!(
                        "the word is not a BRX/BRXU whose immediate this modifier can decode on \
                         sm_{sm}"
                    ),
                    Err(why) => why.clone(),
                };
                return Err(format!(
                    "indirect branch at {:#x} -> {:#x} moved relative to its targets (or its \
                     word changed), so its .nv.constant2 jump table must be regenerated, but {why}",
                    m.old_branch, m.new_branch
                ));
            }
        }
    }
    // Only a decoded word asks for a rewrite, so a cubin with no table SM returns here with its
    // tables left alone, and past here the SM is the cubin's own.
    if !decoded.iter().any(|d| d.rewrite) {
        return Ok(());
    }
    if let Some(b) = opaque.first() {
        return Err(format!(
            "the jump table needs regenerating, but the indirect branch at {b:#x} is not a \
             BRX/BRXU word decodable on sm_{}, so its table run cannot be located and the \
             rewrite cannot be proven to leave it intact",
            cb.sm_arch()
        ));
    }
    let c2 = k.const2_section.ok_or_else(|| {
        format!(
            "an indirect branch moved relative to its targets, but the kernel has no \
             .nv.constant2.{} jump table",
            k.name
        )
    })?;
    let c2_name = cb.elf.section_name(c2);
    refuse_relocated(cb, k, c2, "regenerating")?;

    let data = cb.elf.sections[c2].data.clone();
    let mut runs: Vec<Vec<usize>> = Vec::with_capacity(decoded.len());
    let mut sharing: HashMap<&[u32], usize> = HashMap::new();
    for d in &decoded {
        if d.old.is_empty() {
            runs.push(Vec::new());
            continue;
        }
        let found = match declared.get(&d.m.old_branch) {
            Some(&at) => {
                let (at, n) = (at as usize, 4 * d.old.len());
                if at.checked_add(n).is_none_or(|end| end > data.len())
                    || words_at(&data, at, d.old.len()) != d.old
                {
                    return Err(format!(
                        "jtrun: {c2_name} does not hold the entries the BRX at {:#x} implies \
                         ({}) at byte {at:#x}",
                        d.m.old_branch,
                        hex_list(&d.old)
                    ));
                }
                vec![at]
            }
            None => find_runs(&data, &d.old),
        };
        if found.is_empty() {
            return Err(format!(
                "indirect branch at {:#x}: no 4-byte-aligned run of {c2_name} holds the entries \
                 its BRX implies ({}), so the jump table cannot be located",
                d.m.old_branch,
                hex_list(&d.old)
            ));
        }
        *sharing.entry(&d.old).or_default() += 1;
        runs.push(found);
    }
    // Exactly one table copy is required: another may be ordinary matching constants.
    // Without tracing which LDC c[0x2] feeds BRX, rewriting both could corrupt data.
    for (d, found) in decoded.iter().zip(&runs) {
        let readers = sharing.get(d.old.as_slice()).copied().unwrap_or(0);
        if d.rewrite && found.len() > 1 {
            return Err(format!(
                "indirect branch at {:#x}: its jump-table run ({}) occurs {} times in {c2_name} \
                 (at {}), read by {readers} branch(es); which copy each BRX loads is ambiguous, \
                 and rewriting every copy could overwrite ordinary constants",
                d.m.old_branch,
                hex_list(&d.old),
                found.len(),
                found
                    .iter()
                    .map(|p| format!("{p:#x}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            ));
        }
    }
    // Plan every byte; two records that claim one byte must agree on it.
    let mut plan: Vec<Option<(u8, u32)>> = vec![None; data.len()];
    for (d, found) in decoded.iter().zip(&runs) {
        let bytes: Vec<u8> = d.new.iter().flat_map(|e| e.to_le_bytes()).collect();
        for &p in found {
            for (i, &b) in bytes.iter().enumerate() {
                match plan[p + i] {
                    Some((x, other)) if x != b => {
                        return Err(format!(
                            "indirect branches at {other:#x} and {:#x} need different values at \
                             byte {:#x} of {c2_name} (their jump-table runs overlap or are \
                             shared), so no single table serves both",
                            d.m.old_branch,
                            p + i
                        ));
                    }
                    Some(_) => {}
                    None => plan[p + i] = Some((b, d.m.old_branch)),
                }
            }
        }
    }
    let new_data: Vec<u8> = data
        .iter()
        .zip(&plan)
        .map(|(&old, p)| p.map_or(old, |(b, _)| b))
        .collect();
    if new_data != data {
        if let Some(a) = alias {
            return Err(format!(
                "{a}; regenerating an aliased jump table is not supported"
            ));
        }
        cb.set_section_data(c2, new_data);
    }
    Ok(())
}

/// Refuse a `.nv.constant2` that is relocated: a non-empty REL/RELA section
/// applying to it, or `EIATTR_JUMPTABLE_RELOCS` in the kernel's `.nv.info`.
/// `doing` names the edit ("regenerating", "copying").
fn refuse_relocated(
    cb: &Cubin,
    k: &KernelInfo,
    c2: usize,
    doing: &str,
) -> std::result::Result<(), String> {
    let c2_name = cb.elf.section_name(c2);
    for (i, s) in cb.elf.sections.iter().enumerate() {
        let h = &s.header;
        if (h.sh_type == elf::SHT_RELA || h.sh_type == elf::SHT_REL)
            && h.sh_info as usize == c2
            && h.sh_size != 0
        {
            return Err(format!(
                "{} relocates the jump table {c2_name}; {doing} a relocated table is not \
                 supported",
                cb.elf.section_name(i)
            ));
        }
    }
    if let Some(isec) = k.info_section {
        if nvinfo::parse(&cb.elf.sections[isec].data)
            .iter()
            .any(|e| e.attr == nvinfo::attr::JUMPTABLE_RELOCS)
        {
            return Err(format!(
                "the kernel carries EIATTR_JUMPTABLE_RELOCS, so {c2_name} is relocated at load; \
                 {doing} it is not supported"
            ));
        }
    }
    Ok(())
}

/// The input `.nv.constant2.<kernel>` of `k`, or an `Err` naming `why`.
fn const2_of(k: &KernelInfo, why: &str) -> std::result::Result<usize, String> {
    k.const2_section.ok_or_else(|| {
        format!(
            "{why}, but the kernel has no .nv.constant2.{} jump table",
            k.name
        )
    })
}

/// The input entries of the record `b`: `t - (b + 16) - imm` from the input
/// body's `BRX` word, or an `Err` naming why they cannot be read.
fn input_entries(
    b: &nvinfo::IndirectBranch,
    old_text: &[u8],
    sm: u32,
) -> std::result::Result<Vec<u32>, String> {
    let at = b.branch_offset;
    let w = word_at(old_text, at).ok_or_else(|| {
        format!("indirect branch offset {at:#x} is not an instruction of the input body")
    })?;
    let imm = brx_imm(w, sm).ok_or_else(|| {
        if imm_layout(sm).is_none() {
            format!(
                "sm_{sm} has no verified BRX/BRXU immediate layout (jumptable.rs imm_layout), \
                 so the run the BRX at {at:#x} reads cannot be computed"
            )
        } else {
            format!(
                "the input word at {at:#x} is not a BRX/BRXU whose immediate decodes on sm_{sm}"
            )
        }
    })?;
    entries(at, &b.targets, imm).ok_or_else(|| {
        format!("indirect branch at {at:#x} (BRX imm {imm:#x}): a target lies outside the 32-bit jump-table range")
    })
}

/// The one input record whose branch is `brx`: none, or two (which a
/// declared run or a copy could pair with either), is an `Err`.
fn the_record(
    records: &[nvinfo::IndirectBranch],
    brx: u32,
) -> std::result::Result<&nvinfo::IndirectBranch, String> {
    let mut it = records.iter().filter(|b| b.branch_offset == brx);
    match (it.next(), it.next()) {
        (Some(b), None) => Ok(b),
        (None, _) => Err(format!(
            "the input has no EIATTR_INDIRECT_BRANCH_TARGETS record whose branch is {brx:#x}"
        )),
        (Some(_), Some(_)) => Err(format!(
            "the input has more than one EIATTR_INDIRECT_BRANCH_TARGETS record whose branch is \
             {brx:#x}, so which one its run belongs to is ambiguous"
        )),
    }
}

/// Why `.nv.constant2` (section `c2`) is aliased, or `None`: another
/// section shares its file bytes (the same offset, or an overlap).
/// `relayout` keeps an alias at one offset and `to_bytes` writes sections in
/// index order, so the other section's stale bytes could land over a table
/// written here. Judge it on the INPUT, before the rewrite changes any size:
/// a section grown in place (a `.nv.info` with new EXIT records) still has
/// its old offset until `relayout`, and would otherwise read as an overlap.
pub(crate) fn table_alias(cb: &Cubin, c2: usize) -> Option<String> {
    let h = &cb.elf.sections[c2].header;
    let (lo, hi) = (h.sh_offset, h.sh_offset.saturating_add(h.sh_size));
    for (i, s) in cb.elf.sections.iter().enumerate() {
        let o = &s.header;
        if i == c2 || o.is_nobits() || o.sh_type == elf::SHT_NULL || o.sh_size == 0 {
            continue;
        }
        let (olo, ohi) = (o.sh_offset, o.sh_offset.saturating_add(o.sh_size));
        if olo == lo || (olo < hi && lo < ohi) {
            return Some(format!(
                "{} shares file bytes with {} ({olo:#x}..{ohi:#x} against {lo:#x}..{hi:#x})",
                cb.elf.section_name(c2),
                cb.elf.section_name(i)
            ));
        }
    }
    None
}

/// Check the declared runs ([`TableRun`]) against the INPUT: each names a
/// record's `BRX`, at most once, and the input section holds that record's
/// entries at the declared offset. Returns them by `BRX`. Call it before the
/// table is touched; `records` are the input's records.
pub(crate) fn check_runs(
    cb: &Cubin,
    k: &KernelInfo,
    old_text: &[u8],
    records: &[nvinfo::IndirectBranch],
    runs: &[TableRun],
) -> std::result::Result<HashMap<u32, u32>, String> {
    let mut out = HashMap::new();
    if runs.is_empty() {
        return Ok(out);
    }
    let sm = table_sm(cb).map_err(|why| format!("jtrun: {why}"))?;
    let c2 = const2_of(k, "a jtrun line declares a jump-table run")?;
    let c2_name = cb.elf.section_name(c2);
    let data = &cb.elf.sections[c2].data;
    for r in runs {
        if out.insert(r.brx, r.offset).is_some() {
            return Err(format!("jtrun: the BRX at {:#x} is declared twice", r.brx));
        }
        let b = the_record(records, r.brx).map_err(|e| format!("jtrun: {e}"))?;
        let want = input_entries(b, old_text, sm).map_err(|e| format!("jtrun: {e}"))?;
        let at = r.offset as usize;
        let held = at.is_multiple_of(4)
            && at
                .checked_add(want.len() * 4)
                .is_some_and(|end| end <= data.len())
            && data[at..at + want.len() * 4]
                .chunks_exact(4)
                .zip(&want)
                .all(|(c, &e)| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == e);
        if !held {
            return Err(format!(
                "jtrun: {c2_name} does not hold the entries the BRX at {:#x} implies ({}) at \
                 byte {:#x} (4-aligned, inside its {} bytes)",
                r.brx,
                hex_list(&want),
                r.offset,
                data.len()
            ));
        }
    }
    Ok(out)
}

/// The jump-table copies of an edit, checked and computed before any table
/// is touched ([`plan_copies`]); [`write_copies`] applies them.
pub(crate) struct CopyPlan {
    c2: usize,
    plan: Vec<Option<(u8, u32)>>,
    records: Vec<nvinfo::IndirectBranch>,
    report: TableCopyReport,
}

/// Check and compute the jump-table copies of `edit` (the `.map`'s `jtcopy`
/// lines) against the input and the new body: each copy names an input
/// record, as many targets, `new` rows, a `BRX`/`BRXU` of the original's
/// kind whose immediate decodes; the original's run is found once (or
/// declared); the doubled section stays within 0x8000 bytes, where a copied
/// `LDC` still reaches it. `old_text` and `old_table`
/// are the input body and section bytes, `records` the input's records,
/// `is_new[i]` whether new-body row `i` is a `new` row, `runs` the checked
/// declared runs, `alias` the input's [`table_alias`]. Returns `None` when
/// `edit` copies nothing.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_copies(
    cb: &Cubin,
    k: &KernelInfo,
    old_text: &[u8],
    old_table: Option<&[u8]>,
    records: &[nvinfo::IndirectBranch],
    is_new: &[bool],
    edit: &TableEdit,
    runs: &HashMap<u32, u32>,
    alias: Option<&str>,
) -> std::result::Result<Option<CopyPlan>, String> {
    if edit.copies.is_empty() {
        if let Some(s) = edit.copy_offset {
            return Err(format!(
                "jtcopy-offset {s:#x} is given, but no jtcopy line copies a table"
            ));
        }
        return Ok(None);
    }
    let sm = table_sm(cb).map_err(|why| format!("jtcopy: {why}"))?;
    if imm_layout(sm).is_none() {
        return Err(format!(
            "sm_{sm} has no verified BRX/BRXU immediate layout (jumptable.rs imm_layout), so no \
             jump table can be copied"
        ));
    }
    let c2 = const2_of(k, "a jtcopy line copies a jump table")?;
    let old_table =
        old_table.ok_or_else(|| format!("kernel {} has no input jump table", k.name))?;
    refuse_relocated(cb, k, c2, "copying")?;
    if let Some(a) = alias {
        return Err(format!(
            "{a}; copying an aliased jump table is not supported"
        ));
    }
    let c2_name = cb.elf.section_name(c2);
    let size = old_table.len() as u64;
    let s = try_copy_offset(size, cb.elf.sections[c2].header.sh_addralign)
        .ok_or_else(|| format!("{c2_name} copy offset overflows u64"))?;
    let after = s
        .checked_add(size)
        .ok_or_else(|| format!("{c2_name} size overflows u64"))?;
    if after > COPY_REACH_BYTES as u64 {
        return Err(format!(
            "copying {c2_name} ({size:#x} bytes) puts the copy at {s:#x} and makes the section \
             {after:#x} bytes, past {:#x}: a register-indexed LDC's signed 16-bit immediate \
             cannot reach a copied run there (the bank itself holds 64 KiB, {:#x})",
            COPY_REACH_BYTES, CONSTANT_BANK_BYTES
        ));
    }
    let (s, size, after) = (s as u32, size as u32, after as u32);
    if let Some(given) = edit.copy_offset {
        if given != s {
            return Err(format!(
                "jtcopy-offset {given:#x} is not this kernel's copy offset: S = {size:#x} \
                 ({c2_name}'s size) rounded up to {:#x} = {s:#x}",
                copy_alignment(cb.elf.sections[c2].header.sh_addralign)
            ));
        }
    }

    let new_text = &cb.elf.sections[k.text_section].data;
    let row_is_new = |at: u32| {
        at.is_multiple_of(INSTR_BYTES) && is_new.get((at / INSTR_BYTES) as usize) == Some(&true)
    };
    let mut copies: Vec<&TableCopy> = edit.copies.iter().collect();
    copies.sort_by_key(|c| c.copy);
    let mut seen_brx = HashSet::new();
    let mut plan: Vec<Option<(u8, u32)>> = vec![None; size as usize];
    let mut out: Vec<CopiedRun> = Vec::new();
    let mut new_records: Vec<nvinfo::IndirectBranch> = Vec::new();
    for c in &copies {
        let at = format!("jtcopy {:#x} -> {:#x}", c.brx, c.copy);
        if !seen_brx.insert(c.brx) {
            return Err(format!("{at}: the BRX at {:#x} is copied twice", c.brx));
        }
        if out.iter().any(|o| o.copy == c.copy) {
            return Err(format!(
                "{at}: two jtcopy lines name the copy BRX at {:#x}",
                c.copy
            ));
        }
        let b = the_record(records, c.brx).map_err(|e| format!("{at}: {e}"))?;
        if c.targets.len() != b.targets.len() {
            return Err(format!(
                "{at}: the copy lists {} targets, but the original record lists {}",
                c.targets.len(),
                b.targets.len()
            ));
        }
        if !row_is_new(c.copy) {
            return Err(format!(
                "{at}: the copy BRX must be a `new` row of the new body, and {:#x} is not",
                c.copy
            ));
        }
        if let Some(t) = c.targets.iter().find(|&&t| !row_is_new(t)) {
            return Err(format!(
                "{at}: copy target {t:#x} is not a `new` row of the new body (a copy's targets \
                 are its own rows)"
            ));
        }
        let (ow, nw) = (
            word_at(old_text, c.brx)
                .ok_or_else(|| format!("{at}: {:#x} is not an input row", c.brx))?,
            word_at(new_text, c.copy)
                .ok_or_else(|| format!("{at}: {:#x} is not a new-body row", c.copy))?,
        );
        let old = input_entries(b, old_text, sm).map_err(|e| format!("{at}: {e}"))?;
        let imm = brx_imm(nw, sm).ok_or_else(|| {
            format!("{at}: the new-body word at {:#x} is not a BRX/BRXU whose immediate decodes on sm_{sm}", c.copy)
        })?;
        let kind = |w: &[u8]| {
            if u16::from_le_bytes([w[0], w[1]]) & 0xfff == BRX_OPCODE as u16 {
                "BRX"
            } else {
                "BRXU"
            }
        };
        if kind(ow) != kind(nw) {
            return Err(format!(
                "{at}: the original is a {} and the copy a {}",
                kind(ow),
                kind(nw)
            ));
        }
        let run =
            match runs.get(&c.brx) {
                Some(&r) => r as usize,
                None => {
                    let found = find_runs(old_table, &old);
                    match found.as_slice() {
                        [one] => *one,
                        [] => {
                            return Err(format!(
                                "{at}: no 4-byte-aligned run of {c2_name} holds the entries the \
                             original BRX implies ({}), so the run to copy cannot be located",
                                hex_list(&old)
                            ))
                        }
                        many => {
                            return Err(format!(
                            "{at}: the original's run ({}) occurs {} times in {c2_name} (at {}), \
                             so which one it reads is ambiguous; name it with a jtrun line",
                            hex_list(&old),
                            many.len(),
                            many.iter().map(|p| format!("{p:#x}")).collect::<Vec<_>>().join(" ")
                        ))
                        }
                    }
                }
            };
        let new = entries(c.copy, &c.targets, imm).ok_or_else(|| {
            format!(
                "{at} (BRX imm {imm:#x}): a copy target lies outside the 32-bit jump-table range"
            )
        })?;
        if !old.iter().any(|&e| (e as i32) < 0) && new.iter().any(|&e| (e as i32) < 0) {
            return Err(format!(
                "{at}: the copy's run would hold a negative entry ({}), and the original holds \
                 none, so how the kernel widens it is unproven",
                hex_list(&new)
            ));
        }
        for (i, b) in new.iter().flat_map(|e| e.to_le_bytes()).enumerate() {
            match plan[run + i] {
                Some((x, other)) if x != b => {
                    return Err(format!(
                        "{at}: its run and the copy of the BRX at {other:#x} need different \
                         values at byte {:#x} of {c2_name}",
                        s as usize + run + i
                    ));
                }
                Some(_) => {}
                None => plan[run + i] = Some((b, c.brx)),
            }
        }
        new_records.push(nvinfo::IndirectBranch {
            branch_offset: c.copy,
            reserved: 0,
            targets: c.targets.clone(),
        });
        out.push(CopiedRun {
            brx: c.brx,
            copy: c.copy,
            run: run as u32,
            copy_run: s + run as u32,
            targets: c.targets.clone(),
            entries: new,
        });
    }

    Ok(Some(CopyPlan {
        c2,
        plan,
        records: new_records,
        report: TableCopyReport {
            section: c2_name,
            offset: s,
            bytes_before: size,
            bytes_after: after,
            copies: out,
        },
    }))
}

/// Apply a [`CopyPlan`] to the edited cubin, after [`regenerate`] (so the
/// first half holds the original runs as that edit leaves them): the section
/// becomes the first half, zeros up to `S`, and the first half again with
/// each copy's run written over its original's; each copy `BRX`'s
/// `EIATTR_INDIRECT_BRANCH_TARGETS` record follows the kernel's own.
pub(crate) fn write_copies(
    cb: &mut Cubin,
    k: &KernelInfo,
    p: CopyPlan,
) -> std::result::Result<TableCopyReport, String> {
    let r = p.report;
    let first = cb.elf.sections[p.c2].data.clone();
    if first.len() != r.bytes_before as usize {
        return Err(format!("{} changed size during the edit", r.section));
    }
    let mut data = first.clone();
    data.resize(r.offset as usize, 0);
    data.extend(
        first
            .iter()
            .zip(&p.plan)
            .map(|(&b, x)| x.map_or(b, |(v, _)| v)),
    );
    debug_assert_eq!(data.len(), r.bytes_after as usize);
    cb.set_section_data(p.c2, data);

    // In the last EIATTR_INDIRECT_BRANCH_TARGETS entry (ptxas writes one per
    // kernel), after the kernel's own records.
    let isec = k.info_section.ok_or_else(|| {
        format!(
            "kernel {} has no .nv.info section for the copies' records",
            k.name
        )
    })?;
    let mut info = nvinfo::parse_exact(&cb.elf.sections[isec].data).map_err(|ok| {
        format!(
            "the edited .nv.info.{} does not re-serialize (only {ok} bytes do)",
            k.name
        )
    })?;
    let idx = info
        .iter()
        .rposition(|e| e.attr == nvinfo::attr::INDIRECT_BRANCH_TARGETS)
        .unwrap_or_else(|| {
            info.push(nvinfo::Entry {
                fmt: nvinfo::EiFmt::Sval,
                attr: nvinfo::attr::INDIRECT_BRANCH_TARGETS,
                payload: Vec::new(),
            });
            info.len() - 1
        });
    let e = &mut info[idx];
    let mut recs = nvinfo::try_parse_indirect_branch_targets(&e.payload)?;
    if let Some(dup) = p
        .records
        .iter()
        .find(|n| recs.iter().any(|r| r.branch_offset == n.branch_offset))
    {
        return Err(format!(
            "the copy BRX at {:#x} already has an EIATTR_INDIRECT_BRANCH_TARGETS record",
            dup.branch_offset
        ));
    }
    recs.extend(p.records);
    e.payload = nvinfo::encode_indirect_branch_targets(&recs);
    if e.payload.len() > u16::MAX as usize {
        return Err(format!(
            "the copies' records make EIATTR_INDIRECT_BRANCH_TARGETS {} bytes, past the {} an \
             attribute can hold",
            e.payload.len(),
            u16::MAX
        ));
    }
    cb.try_set_nvinfo_entries(isec, &info).map_err(|e| e.to_string())?;
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(lo: u64, hi: u64) -> Vec<u8> {
        let mut v = lo.to_le_bytes().to_vec();
        v.extend_from_slice(&hi.to_le_bytes());
        v
    }

    #[test]
    fn decodes_compiler_words() {
        // ptxas output, displacement as cuobjdump prints it.
        let cases: [(u64, u64, u32, i64); 6] = [
            (0xfffffffc04c47949, 0x000fea000383ffff, 120, -0xf0), // BRX R4 -0xf0
            (0xfffffffc04947949, 0x000fea000383ffff, 120, -0x1b0), // BRX R4 -0x1b0
            (0xfffffffc04b07958, 0x002fea000b83ffff, 120, -0x140), // BRXU UR4 -0x140
            (0xfffffffc02b07949, 0x000fea000383ffff, 90, -0x140), // BRX R2 -0x140
            (0xfffffef002007949, 0x000fea000383ffff, 75, -0x110), // BRX R2 -0x110
            (0xfffffe4002007949, 0x000fea000383ffff, 75, -0x1c0), // BRX R2 -0x1c0
        ];
        for (lo, hi, sm, want) in cases {
            assert_eq!(brx_imm(&word(lo, hi), sm), Some(want), "{lo:#x} sm_{sm}");
        }
    }

    /// Encode `imm` into a BRX word the way the layout says; nvdisasm printed
    /// these back as the same displacement on every listed arch.
    fn encode(base: &[u8], sm: u32, imm: i64) -> Vec<u8> {
        let mut w = u128::from_le_bytes(base.try_into().unwrap());
        let f = (imm / 4) as i128 as u128;
        let m48 = (1u128 << 48) - 1;
        w &= !(m48 << 34);
        match imm_layout(sm).unwrap() {
            ImmLayout::Bits34 => w |= (f & m48) << 34,
            ImmLayout::Bits16And34 => {
                w &= !(0xffu128 << 16);
                w |= (f & 0xff) << 16;
                w |= ((f >> 8) & m48) << 34;
            }
        }
        w.to_le_bytes().to_vec()
    }

    #[test]
    fn round_trips_wide_displacements() {
        let a = word(0xfffffef002007949, 0x000fea000383ffff);
        let b = word(0xfffffffc04c47949, 0x000fea000383ffff);
        let imms = [
            0x10i64,
            -0x10,
            0x12345670,
            -0x12345670,
            0x7ffffff0,
            -0x80000000,
            0x123456789a0,
            -0x123456789a0,
        ];
        for imm in imms {
            for sm in [75, 80, 86, 89] {
                assert_eq!(
                    brx_imm(&encode(&a, sm, imm), sm),
                    Some(imm),
                    "sm_{sm} {imm:#x}"
                );
            }
            for sm in [90, 100, 103, 110, 120, 121] {
                assert_eq!(
                    brx_imm(&encode(&b, sm, imm), sm),
                    Some(imm),
                    "sm_{sm} {imm:#x}"
                );
            }
        }
    }

    #[test]
    fn refuses_what_it_cannot_decode() {
        let brx = word(0xfffffffc04c47949, 0x000fea000383ffff);
        // An arch with no verified layout.
        assert_eq!(brx_imm(&brx, 70), None);
        assert_eq!(brx_imm(&brx, 200), None);
        // BRX with bit 91 set, BRXU with it clear: not BRX/BRXU.
        let mut flipped = brx.clone();
        flipped[11] ^= 0x08;
        assert_eq!(brx_imm(&flipped, 120), None);
        // A BRA word.
        assert_eq!(
            brx_imm(&word(0x0000000000300947, 0x000fea0003800000), 120),
            None
        );
        // Turing: bits 16..24 set are not part of the encoding.
        assert_eq!(
            brx_imm(&word(0xfffffef002017949, 0x000fea000383ffff), 75),
            None
        );
        // Wrong length.
        assert_eq!(brx_imm(&brx[..8], 120), None);
    }
}
