// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! Kernel code replacement, splicing, provenance-guided rewriting, and symbol/relocation fixups.

use std::collections::{HashMap, HashSet};

use crate::elf::{self, Rela, Symbol};
use crate::jumptable::{self, MovedBranch, TableCopyReport, TableEdit};
use crate::nvinfo::{self, Entry};

use super::{opcode, Cubin, Error, KernelInfo, ResourceEdit, Result, INSTR_BYTES};

/// An instruction and its original offset, or `None` for new code.
#[derive(Clone, Debug, Default)]
pub struct Instruction {
    /// The instruction's machine-code bytes (16 for Volta+).
    pub bytes: Vec<u8>,
    /// Original byte offset, or `None` when synthesized; referenced metadata follows this identity.
    pub origin: Option<u32>,
    /// Register the new offset in these stride-1 `EIATTR_*` lists (e.g. a new `EXIT`).
    pub register: Vec<u8>,
    /// For a new instruction, the original one it copies verbatim.
    pub copy_of: Option<u32>,
}

impl Instruction {
    /// An instruction copied from the original kernel at `origin`.
    pub fn moved(bytes: Vec<u8>, origin: u32) -> Instruction {
        Instruction {
            bytes,
            origin: Some(origin),
            register: Vec::new(),
            copy_of: None,
        }
    }
    /// A brand-new instruction with no original counterpart.
    pub fn new(bytes: Vec<u8>) -> Instruction {
        Instruction {
            bytes,
            origin: None,
            register: Vec::new(),
            copy_of: None,
        }
    }
    /// A new instruction that copies the original one at `of` verbatim.
    pub fn copy(bytes: Vec<u8>, of: u32) -> Instruction {
        Instruction {
            bytes,
            origin: None,
            register: Vec::new(),
            copy_of: Some(of),
        }
    }
}

fn listed_offsets(entries: &[Entry]) -> HashSet<u32> {
    let mut out = HashSet::new();
    for e in entries {
        if let nvinfo::OffsetLayout::Strided { stride, word } = nvinfo::offset_layout(e.attr) {
            let words = e.u32_list();
            out.extend(
                words
                    .chunks(stride)
                    .filter(|r| r.len() == stride)
                    .map(|r| r[word]),
            );
        }
    }
    out
}

fn coop_masks_after(
    entries: &[Entry],
    remap: &dyn Fn(u32) -> Option<u32>,
    registers_coop: bool,
    copies: &[(u32, u32)],
) -> std::result::Result<Option<Vec<u32>>, String> {
    use nvinfo::attr::{COOP_GROUP_INSTR_OFFSETS, COOP_GROUP_MASK_REGIDS};
    let masks: Vec<&Entry> = entries
        .iter()
        .filter(|e| e.attr == COOP_GROUP_MASK_REGIDS)
        .collect();
    if masks.is_empty() {
        return Ok(None);
    }
    if registers_coop {
        return Err("a new instruction registers in EIATTR_COOP_GROUP_INSTR_OFFSETS, but \
                    EIATTR_COOP_GROUP_MASK_REGIDS needs a word for it that the edit cannot know"
            .to_string());
    }
    let lists: Vec<&Entry> = entries
        .iter()
        .filter(|e| e.attr == COOP_GROUP_INSTR_OFFSETS)
        .collect();
    let offsets: Vec<u32> = lists.iter().flat_map(|e| e.u32_list()).collect();
    let keep: Vec<bool> = offsets.iter().map(|&o| remap(o).is_some()).collect();
    let copied: Vec<usize> = copies
        .iter()
        .filter_map(|&(_, of)| offsets.iter().position(|&o| o == of))
        .collect();
    if keep.iter().all(|&k| k) && copied.is_empty() {
        return Ok(None);
    }
    let words: Vec<u32> = masks.iter().flat_map(|e| e.u32_list()).collect();
    if lists.len() != 1 || masks.len() != 1 || words.len() != offsets.len() {
        return Err(format!(
            "the edit deletes or copies a cooperative-group instruction, and \
             EIATTR_COOP_GROUP_MASK_REGIDS ({} words in {} entries) does not pair up with \
             EIATTR_COOP_GROUP_INSTR_OFFSETS ({} offsets in {} entries), so which mask word goes \
             with it is unknown",
            words.len(),
            masks.len(),
            offsets.len(),
            lists.len()
        ));
    }
    let mut out: Vec<u32> = words
        .iter()
        .zip(&keep)
        .filter_map(|(&w, &k)| k.then_some(w))
        .collect();
    out.extend(copied.iter().map(|&n| words[n]));
    Ok(Some(out))
}

impl Cubin {
    /// Replace assembled text and map old byte offsets to new ones, then relayout.
    pub fn replace_kernel_text<F>(
        &mut self,
        kernel: &str,
        new_text: Vec<u8>,
        remap: F,
    ) -> Result<()>
    where
        F: Fn(u32) -> Option<u32>,
    {
        self.require_editable()?;
        self.transaction(|work| work.replace_kernel_text_in_place(kernel, new_text, &remap))
    }

    fn replace_kernel_text_in_place<F>(
        &mut self,
        kernel: &str,
        new_text: Vec<u8>,
        remap: &F,
    ) -> Result<()>
    where
        F: Fn(u32) -> Option<u32>,
    {
        let k = self
            .kernel(kernel)
            .ok_or_else(|| Error::NoSuchKernel(kernel.to_string()))?;
        let new_size = new_text.len() as u64;

        let orig_symbols = self.elf.symbols();
        let alias = k
            .const2_section
            .and_then(|c| jumptable::table_alias(self, c));

        let orig_text = self.replace_section_data(k.text_section, new_text);
        let orig_text_len = orig_text.len() as u32;
        self.remap_text_symbols(&k, new_size, remap);

        let mut moved: Vec<MovedBranch> = Vec::new();
        if let Some(isec) = k.info_section {
            let mut entries = self.nvinfo_entries_for_edit(isec, kernel)?;
            // The offset lists below are rewritten word by word, keeping a partial last record.
            self.refuse_ragged_record(kernel, isec, &entries, |_, e| {
                matches!(nvinfo::offset_layout(e.attr), nvinfo::OffsetLayout::Strided { .. })
                    .then_some(4)
            })?;
            let code_moves = new_size != u64::from(orig_text_len)
                || (0..orig_text_len)
                    .step_by(INSTR_BYTES as usize)
                    .any(|o| remap(o) != Some(o));
            if code_moves {
                if let Some(reason) = nvinfo::code_move_refusal(&entries) {
                    return Err(Error::InvalidEdit {
                        kernel: kernel.to_string(),
                        reason,
                    });
                }
            }
            for e in &mut entries {
                let attr = e.attr;
                let map_one = |o: u32| -> Result<u32> {
                    remap(o).ok_or(Error::UnmappedOffset {
                        kernel: kernel.to_string(),
                        attr,
                        offset: o,
                    })
                };
                match nvinfo::offset_layout(attr) {
                    nvinfo::OffsetLayout::None => {}
                    nvinfo::OffsetLayout::Strided { stride, word } => {
                        let mut vals = e.u32_list();
                        let mut j = word;
                        while j < vals.len() {
                            vals[j] = map_one(vals[j])?;
                            j += stride;
                        }
                        e.set_u32_list(&vals);
                    }
                    nvinfo::OffsetLayout::IndirectBranchTargets => {
                        let mut branches = nvinfo::try_parse_indirect_branch_targets(&e.payload)
                            .map_err(|reason| Error::InvalidEdit {
                                kernel: kernel.to_string(),
                                reason,
                            })?;
                        for b in &mut branches {
                            let old_branch = b.branch_offset;
                            let old_targets = b.targets.clone();
                            b.branch_offset = map_one(b.branch_offset)?;
                            for t in &mut b.targets {
                                *t = map_one(*t)?;
                            }
                            moved.push(MovedBranch {
                                old_branch,
                                old_targets,
                                new_branch: b.branch_offset,
                                new_targets: b.targets.clone(),
                            });
                        }
                        e.payload = nvinfo::encode_indirect_branch_targets(&branches);
                    }
                }
            }
            self.set_nvinfo_entries_for(isec, &entries, kernel)?;
        }

        self.regenerate_jump_table(&k, &orig_text, &moved, alias.as_deref())?;
        self.fixup_text_relocations(&k, remap, false);
        self.remap_text_addends(kernel, &k, orig_text_len, &orig_symbols, remap)?;
        self.relayout();
        Ok(())
    }

    /// Insert (`delta > 0`) or delete bytes at an aligned offset; other bytes must match the original.
    pub fn splice_kernel_text(
        &mut self,
        kernel: &str,
        new_text: Vec<u8>,
        at: u32,
        delta: i64,
    ) -> Result<()> {
        self.require_editable()?;
        let k = self
            .kernel(kernel)
            .ok_or_else(|| Error::NoSuchKernel(kernel.to_string()))?;
        let old_text = &self.elf.sections[k.text_section].data;
        let at = at as usize;
        let invalid = |reason: String| Error::InvalidEdit {
            kernel: kernel.to_string(),
            reason,
        };

        if let Some(why) = self.elf.header.legacy_abi_refusal() {
            return Err(Error::Elf(elf::Error::Unsupported(why)));
        }
        if self.sm_arch() < 70 {
            return Err(Error::UnsupportedArch { sm: self.sm_arch() });
        }
        if !old_text.len().is_multiple_of(INSTR_BYTES as usize) {
            return Err(invalid(format!(
                "original body length is not a multiple of {INSTR_BYTES}"
            )));
        }
        if at > old_text.len() {
            return Err(invalid(format!(
                "splice offset {at:#x} exceeds the {}-byte body",
                old_text.len()
            )));
        }
        if !at.is_multiple_of(INSTR_BYTES as usize) || delta % i64::from(INSTR_BYTES) != 0 {
            return Err(invalid(format!(
                "splice offset and delta must be {INSTR_BYTES}-byte aligned"
            )));
        }
        let expected_len = (old_text.len() as i128)
            .checked_add(i128::from(delta))
            .filter(|&size| size >= 0 && size <= usize::MAX as i128)
            .ok_or_else(|| invalid("splice size overflows this platform".to_string()))?
            as usize;
        if new_text.len() != expected_len {
            return Err(invalid(format!(
                "delta {delta:+} requires a {expected_len}-byte body, got {} bytes",
                new_text.len()
            )));
        }

        let (inserted, removed) = if delta >= 0 {
            (delta as usize, 0usize)
        } else {
            (0usize, delta.unsigned_abs() as usize)
        };
        let removed_end = at
            .checked_add(removed)
            .filter(|&end| end <= old_text.len())
            .ok_or_else(|| invalid("removed range exceeds the original body".to_string()))?;
        let splice_matches = new_text[..at] == old_text[..at]
            && if delta >= 0 {
                new_text[at + inserted..] == old_text[at..]
            } else {
                new_text[at..] == old_text[removed_end..]
            };
        if !splice_matches {
            return Err(invalid(
                "new body differs outside the declared splice".to_string(),
            ));
        }

        let mut instrs = Vec::with_capacity(new_text.len() / INSTR_BYTES as usize);
        for new_offset in (0..new_text.len()).step_by(INSTR_BYTES as usize) {
            let bytes = new_text[new_offset..new_offset + INSTR_BYTES as usize].to_vec();
            let origin = if delta >= 0 {
                if (at..at + inserted).contains(&new_offset) {
                    None
                } else if new_offset < at {
                    Some(new_offset as u32)
                } else {
                    Some((new_offset - inserted) as u32)
                }
            } else if new_offset < at {
                Some(new_offset as u32)
            } else {
                Some((new_offset + removed) as u32)
            };
            instrs.push(Instruction {
                bytes,
                origin,
                register: Vec::new(),
                copy_of: None,
            });
        }
        self.rewrite_kernel(kernel, &instrs, &ResourceEdit::default())
    }

    /// Rewrite provenance-tagged 16-byte instructions, remap surviving metadata, and relayout.
    pub fn rewrite_kernel(
        &mut self,
        kernel: &str,
        instrs: &[Instruction],
        res: &ResourceEdit,
    ) -> Result<()> {
        self.rewrite_kernel_with_tables(kernel, instrs, res, &TableEdit::default())
            .map(|_| ())
    }

    /// [`Cubin::rewrite_kernel`] plus a jump-table edit (`TOOLCHAIN.md` `jtcopy`, `jtrun`).
    pub fn rewrite_kernel_with_tables(
        &mut self,
        kernel: &str,
        instrs: &[Instruction],
        res: &ResourceEdit,
        tables: &TableEdit,
    ) -> Result<Option<TableCopyReport>> {
        self.require_editable()?;
        self.transaction(|work| work.rewrite_kernel_in_place(kernel, instrs, res, tables))
    }

    fn rewrite_kernel_in_place(
        &mut self,
        kernel: &str,
        instrs: &[Instruction],
        res: &ResourceEdit,
        tables: &TableEdit,
    ) -> Result<Option<TableCopyReport>> {
        let k = self
            .kernel(kernel)
            .ok_or_else(|| Error::NoSuchKernel(kernel.to_string()))?;

        if let Some(why) = self.elf.header.legacy_abi_refusal() {
            return Err(Error::Elf(elf::Error::Unsupported(why)));
        }
        let sm = self.sm_arch();
        if sm < 70 {
            return Err(Error::UnsupportedArch { sm });
        }

        let old_text_len = self.elf.sections[k.text_section].data.len();
        let invalid = |reason: String| Error::InvalidEdit {
            kernel: kernel.to_string(),
            reason,
        };
        if old_text_len > u32::MAX as usize {
            return Err(invalid(
                "original body exceeds the u32 offset model".to_string(),
            ));
        }
        let mut origins = HashSet::new();
        let mut new_len = 0usize;
        for (index, ins) in instrs.iter().enumerate() {
            if ins.bytes.len() != INSTR_BYTES as usize {
                return Err(invalid(format!(
                    "instruction {index} has {} bytes; expected {INSTR_BYTES}",
                    ins.bytes.len()
                )));
            }
            new_len = new_len
                .checked_add(ins.bytes.len())
                .filter(|&size| size <= u32::MAX as usize)
                .ok_or_else(|| invalid("new body exceeds the u32 offset model".to_string()))?;
            if let Some(origin) = ins.origin {
                if !origin.is_multiple_of(INSTR_BYTES) {
                    return Err(invalid(format!(
                        "instruction {index} origin {origin:#x} is not {INSTR_BYTES}-byte aligned"
                    )));
                }
                if (origin as usize)
                    .checked_add(INSTR_BYTES as usize)
                    .is_none_or(|end| end > old_text_len)
                {
                    return Err(invalid(format!(
                        "instruction {index} origin {origin:#x} is outside the {old_text_len}-byte body"
                    )));
                }
                if !origins.insert(origin) {
                    return Err(invalid(format!("duplicate origin {origin:#x}")));
                }
            }
            if let Some(of) = ins.copy_of {
                if let Some(orig) = ins.origin {
                    return Err(invalid(format!(
                        "instruction {index} keeps origin {orig:#x} and also copies {of:#x}; only a \
                         new instruction can be a copy"
                    )));
                }
                if !of.is_multiple_of(INSTR_BYTES)
                    || (of as usize)
                        .checked_add(INSTR_BYTES as usize)
                        .is_none_or(|end| end > old_text_len)
                {
                    return Err(invalid(format!(
                        "instruction {index} copies {of:#x}, which is no instruction of the \
                         {old_text_len}-byte body"
                    )));
                }
            }
            let mut attributes = HashSet::new();
            for &attr in &ins.register {
                if !attributes.insert(attr) {
                    return Err(invalid(format!(
                        "instruction {index} registers attribute {attr:#x} more than once"
                    )));
                }
                if !matches!(
                    nvinfo::offset_layout(attr),
                    nvinfo::OffsetLayout::Strided { stride: 1, word: 0 }
                ) {
                    return Err(invalid(format!(
                        "instruction {index} cannot register non-list attribute {attr:#x}"
                    )));
                }
            }
        }

        let orig_symbols = self.elf.symbols();
        let orig_text_len = old_text_len as u32;
        let orig_table = k.const2_section.map(|c| self.elf.sections[c].data.clone());
        let alias = k
            .const2_section
            .and_then(|c| jumptable::table_alias(self, c));
        let mut orig_records: Vec<nvinfo::IndirectBranch> = Vec::new();

        let mut new_text = Vec::with_capacity(new_len);
        let mut map: HashMap<u32, u32> = HashMap::with_capacity(instrs.len());
        let mut additions: HashMap<u8, Vec<u32>> = HashMap::new();
        let mut copies: Vec<(u32, u32)> = Vec::new();
        let mut cursor = 0u32;
        for ins in instrs {
            if let Some(o) = ins.origin {
                map.insert(o, cursor);
            }
            if let Some(of) = ins.copy_of {
                copies.push((cursor, of));
            }
            for &a in &ins.register {
                additions.entry(a).or_default().push(cursor);
            }
            new_text.extend_from_slice(&ins.bytes);
            cursor += INSTR_BYTES;
        }
        let remap = |o: u32| -> Option<u32> {
            let base = o & !(INSTR_BYTES - 1);
            map.get(&base).map(|n| n + (o & (INSTR_BYTES - 1)))
        };
        let new_size = new_text.len() as u64;

        let orig_text = self.replace_section_data(k.text_section, new_text);
        self.remap_text_symbols(&k, new_size, &remap);

        let mut moved: Vec<MovedBranch> = Vec::new();
        if let Some(isec) = k.info_section {
            let mut entries = self.nvinfo_entries_for_edit(isec, kernel)?;
            let code_moves = new_len != old_text_len
                || instrs
                    .iter()
                    .enumerate()
                    .any(|(i, ins)| ins.origin != Some(i as u32 * INSTR_BYTES));
            if code_moves {
                if let Some(reason) = nvinfo::code_move_refusal(&entries) {
                    return Err(invalid(reason));
                }
            }
            let listed = listed_offsets(&entries);
            for &(at, of) in &copies {
                let copy = &instrs[(at / INSTR_BYTES) as usize].bytes;
                let original = &orig_text[of as usize..(of + INSTR_BYTES) as usize];
                if listed.contains(&of) && opcode(copy) != opcode(original) {
                    return Err(invalid(format!(
                        "the instruction at {at:#x} says it copies {of:#x}, which a table lists, \
                         but has another opcode; only a copy of that instruction joins its \
                         original's tables"
                    )));
                }
            }
            let masks_after = coop_masks_after(
                &entries,
                &remap,
                additions.contains_key(&nvinfo::attr::COOP_GROUP_INSTR_OFFSETS),
                &copies,
            )
            .map_err(invalid)?;
            // The offset tables below are rewritten whole record by whole record, and the mask
            // list word by word, so a ragged tail would be dropped.
            let rewrites_masks = masks_after.is_some();
            self.refuse_ragged_record(kernel, isec, &entries, |_, e| {
                match nvinfo::offset_layout(e.attr) {
                    nvinfo::OffsetLayout::Strided { stride, .. } => Some(4 * stride),
                    _ if rewrites_masks && e.attr == nvinfo::attr::COOP_GROUP_MASK_REGIDS => Some(4),
                    _ => None,
                }
            })?;
            for e in &mut entries {
                if e.attr == nvinfo::attr::COOP_GROUP_MASK_REGIDS {
                    if let Some(words) = &masks_after {
                        e.set_u32_list(words);
                    }
                }
                match nvinfo::offset_layout(e.attr) {
                    nvinfo::OffsetLayout::None => {}
                    nvinfo::OffsetLayout::Strided { stride: 1, .. } => {
                        let old = e.u32_list();
                        let mut v: Vec<u32> = old.iter().copied().filter_map(remap).collect();
                        if let Some(adds) = additions.get(&e.attr) {
                            for a in adds {
                                if !v.contains(a) {
                                    v.push(*a);
                                }
                            }
                        }
                        for &(at, of) in &copies {
                            if old.contains(&of) && !v.contains(&at) {
                                v.push(at);
                            }
                        }
                        e.set_u32_list(&v);
                    }
                    nvinfo::OffsetLayout::Strided { stride, word } => {
                        let words = e.u32_list();
                        let records: Vec<&[u32]> =
                            words.chunks(stride).filter(|r| r.len() == stride).collect();
                        let mut out = Vec::new();
                        for rec in &records {
                            if let Some(n) = remap(rec[word]) {
                                for (j, &wv) in rec.iter().enumerate() {
                                    out.push(if j == word { n } else { wv });
                                }
                            }
                        }
                        for &(at, of) in &copies {
                            for rec in records.iter().filter(|r| r[word] == of) {
                                for (j, &wv) in rec.iter().enumerate() {
                                    out.push(if j == word { at } else { wv });
                                }
                            }
                        }
                        e.set_u32_list(&out);
                    }
                    nvinfo::OffsetLayout::IndirectBranchTargets => {
                        let mut kept = Vec::new();
                        for b in nvinfo::try_parse_indirect_branch_targets(&e.payload)
                            .map_err(invalid)?
                        {
                            orig_records.push(b.clone());
                            let Some(nb) = remap(b.branch_offset) else {
                                continue;
                            };
                            let mut targets = Vec::with_capacity(b.targets.len());
                            for &t in &b.targets {
                                let nt = remap(t).ok_or_else(|| {
                                    invalid(format!(
                                        "indirect branch at {:#x} survives (now {nb:#x}) but \
                                         its target {t:#x} was deleted; its jump-table entry \
                                         would land on the wrong instruction",
                                        b.branch_offset
                                    ))
                                })?;
                                targets.push(nt);
                            }
                            moved.push(MovedBranch {
                                old_branch: b.branch_offset,
                                old_targets: b.targets.clone(),
                                new_branch: nb,
                                new_targets: targets.clone(),
                            });
                            kept.push(nvinfo::IndirectBranch {
                                branch_offset: nb,
                                reserved: b.reserved,
                                targets,
                            });
                        }
                        e.payload = nvinfo::encode_indirect_branch_targets(&kept);
                    }
                }
            }
            for (&attr, adds) in &additions {
                if !matches!(
                    nvinfo::offset_layout(attr),
                    nvinfo::OffsetLayout::Strided { stride: 1, .. }
                ) {
                    continue;
                }
                if entries.iter().any(|e| e.attr == attr) {
                    continue;
                }
                let mut e = Entry {
                    fmt: nvinfo::EiFmt::Sval,
                    attr,
                    payload: Vec::new(),
                };
                let mut v = adds.clone();
                v.sort_unstable();
                v.dedup();
                e.set_u32_list(&v);
                entries.push(e);
            }
            if let Some(e) = entries
                .iter()
                .find(|e| matches!(e.fmt, nvinfo::EiFmt::Sval) && e.payload.len() > u16::MAX as usize)
            {
                return Err(invalid(format!(
                    "the edit would grow attribute {:#04x} to {} bytes, past the 65535 a .nv.info \
                     record can hold",
                    e.attr,
                    e.payload.len()
                )));
            }
            self.set_nvinfo_entries_for(isec, &entries, kernel)?;
        }

        let edit_err = |reason: String| Error::InvalidEdit {
            kernel: kernel.to_string(),
            reason,
        };
        let runs = jumptable::check_runs(self, &k, &orig_text, &orig_records, &tables.runs)
            .map_err(edit_err)?;
        let is_new: Vec<bool> = instrs.iter().map(|i| i.origin.is_none()).collect();
        let copy_plan = jumptable::plan_copies(
            self,
            &k,
            &orig_text,
            orig_table.as_deref(),
            &orig_records,
            &is_new,
            tables,
            &runs,
            alias.as_deref(),
        )
        .map_err(edit_err)?;
        let copies_set: HashSet<u32> = tables.copies.iter().map(|c| c.copy).collect();
        jumptable::regenerate(
            self,
            &k,
            &orig_text,
            &moved,
            &copies_set,
            &runs,
            alias.as_deref(),
        )
        .map_err(edit_err)?;
        let report = match copy_plan {
            Some(p) => Some(jumptable::write_copies(self, &k, p).map_err(edit_err)?),
            None => None,
        };

        self.fixup_text_relocations(&k, &remap, true);
        self.remap_text_addends(kernel, &k, orig_text_len, &orig_symbols, &remap)?;

        if let Some(rc) = res.regcount {
            self.set_global_kernel_value_checked(kernel, k.sym_index, nvinfo::attr::REGCOUNT, rc)?;
            self.sync_sh_info_regcount(k.text_section, rc);
        }
        if let Some(fs) = res.frame_size {
            self.set_global_kernel_value_checked(
                kernel,
                k.sym_index,
                nvinfo::attr::FRAME_SIZE,
                fs,
            )?;
        }
        if let Some(sh) = res.shared_bytes {
            if let Some(si) = self.elf.find_section(&format!(".nv.shared.{kernel}")) {
                self.elf.sections[si].header.sh_size = sh;
            }
        }

        self.relayout();
        Ok(report)
    }

    fn regenerate_jump_table(
        &mut self,
        k: &KernelInfo,
        orig_text: &[u8],
        moved: &[MovedBranch],
        alias: Option<&str>,
    ) -> Result<()> {
        let empty_set = HashSet::new();
        let empty_map = HashMap::new();
        jumptable::regenerate(self, k, orig_text, moved, &empty_set, &empty_map, alias).map_err(
            |reason| Error::InvalidEdit {
                kernel: k.name.clone(),
                reason,
            },
        )
    }

    fn remap_text_symbols<F>(&mut self, k: &KernelInfo, new_size: u64, remap: &F)
    where
        F: Fn(u32) -> Option<u32>,
    {
        let mut symbols = self.elf.symbols();
        let mut dirty = false;
        for (i, s) in symbols.iter_mut().enumerate() {
            if usize::from(s.st_shndx) != k.text_section {
                continue;
            }
            if i == k.sym_index {
                s.st_size = new_size;
                dirty = true;
            } else if s.st_value != 0 {
                if let Some(n) = u32::try_from(s.st_value).ok().and_then(remap) {
                    let end = s.st_value.saturating_add(s.st_size);
                    if s.st_size != 0 && end <= k.size {
                        let mut at = end;
                        let new_end = loop {
                            if at >= k.size {
                                break new_size;
                            }
                            match u32::try_from(at).ok().and_then(remap) {
                                Some(e) => break u64::from(e),
                                None => at = (at | 0xf) + 1,
                            }
                        };
                        if new_end >= u64::from(n) {
                            s.st_size = new_end - u64::from(n);
                        }
                    }
                    s.st_value = u64::from(n);
                    dirty = true;
                }
            }
        }
        if dirty {
            self.set_symbols(&symbols);
        }
    }

    fn fixup_text_relocations<F>(&mut self, k: &KernelInfo, remap: &F, drop_unmapped: bool)
    where
        F: Fn(u32) -> Option<u32>,
    {
        for ri in 0..self.elf.sections.len() {
            let h = &self.elf.sections[ri].header;
            if h.sh_info as usize != k.text_section {
                continue;
            }
            let size = match h.sh_type {
                elf::SHT_REL => elf::Rel::SIZE,
                elf::SHT_RELA => Rela::SIZE,
                _ => continue,
            };
            let data = &self.elf.sections[ri].data;
            let mut bytes = Vec::with_capacity(data.len());
            let mut dirty = false;
            for record in data.chunks_exact(size) {
                let &[a, b, c, d, e, f, g, h, ..] = record else {
                    continue;
                };
                let offset = u64::from_le_bytes([a, b, c, d, e, f, g, h]);
                match u32::try_from(offset).ok().and_then(remap) {
                    Some(n) => {
                        dirty |= u64::from(n) != offset;
                        bytes.extend_from_slice(&u64::from(n).to_le_bytes());
                        bytes.extend_from_slice(&record[8..]);
                    }
                    None if drop_unmapped => dirty = true,
                    None => bytes.extend_from_slice(record),
                }
            }
            if dirty {
                self.set_section_data(ri, bytes);
            }
        }
    }

    fn remap_text_addends<F>(
        &mut self,
        kernel: &str,
        k: &KernelInfo,
        orig_text_len: u32,
        orig_symbols: &[Symbol],
        remap: &F,
    ) -> Result<()>
    where
        F: Fn(u32) -> Option<u32>,
    {
        let cur_symbols = self.elf.symbols();
        let new_text_len = self.elf.sections[k.text_section].data.len() as u32;
        for ri in 0..self.elf.sections.len() {
            if self.elf.sections[ri].header.sh_type != elf::SHT_RELA {
                continue;
            }
            let target = self.elf.sections[ri].header.sh_info as usize;
            let tname = self.elf.section_name_str(target);
            let is_debug = tname.starts_with(".debug") || tname.starts_with(".nv_debug");
            let mut relas = self.elf.relas(ri);
            let mut changed = false;
            for r in &mut relas {
                let si = r.r_sym as usize;
                let Some(osym) = orig_symbols.get(si) else {
                    continue;
                };
                if usize::from(osym.st_shndx) != k.text_section {
                    continue;
                }
                let old_target = elf::rela_target(osym.st_value, r.r_addend);
                if old_target < 0 || old_target > i64::from(orig_text_len) {
                    continue;
                }
                let old_target_u32 = old_target as u32;
                let new_target = if old_target_u32 == orig_text_len {
                    new_text_len
                } else {
                    match remap(old_target_u32) {
                        Some(t) => t,
                        None if is_debug => continue,
                        None => {
                            return Err(Error::UnmappedAddend {
                                kernel: kernel.to_string(),
                                offset: old_target_u32,
                            })
                        }
                    }
                };
                let new_sym_val = cur_symbols
                    .get(si)
                    .map(|s| s.st_value)
                    .unwrap_or(osym.st_value);
                let new_addend = elf::rela_addend(i64::from(new_target), new_sym_val);
                if new_addend != r.r_addend {
                    r.r_addend = new_addend;
                    changed = true;
                }
            }
            if changed {
                let mut bytes = vec![0u8; relas.len() * Rela::SIZE];
                for (j, r) in relas.iter().enumerate() {
                    r.write(&mut bytes[j * Rela::SIZE..(j + 1) * Rela::SIZE]);
                }
                self.set_section_data(ri, bytes);
            }
        }
        Ok(())
    }
}
