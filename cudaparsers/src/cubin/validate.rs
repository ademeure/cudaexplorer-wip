// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! Consistency checks and stored-offset enumeration for cubin edits.

use std::collections::{HashMap, HashSet};

use crate::elf::{self, Symbol};
use crate::nvinfo::{self, Namespace};

use super::{Cubin, KernelInfo, Result};

/// A category of place that stores a text offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SiteKind {
    /// A symbol (`st_value`) pointing into the text — internal function/label.
    Symbol,
    /// A `.nv.info` instruction-offset attribute word.
    NvInfoOffset,
    /// The offset of an indirect branch instruction in `EIATTR_INDIRECT_BRANCH_TARGETS`.
    IndirectBranchSite,
    /// A target offset in `EIATTR_INDIRECT_BRANCH_TARGETS`.
    IndirectBranchTarget,
    /// BRX table words are `target - (branch + 16) - imm`, not absolute text offsets.
    /// `validate()` therefore does not range-check them.
    JumpTableEntry,
    /// A relocation `r_offset` landing in the text.
    Relocation,
}

/// A stored text offset; branch immediates remain the assembler's responsibility.
#[derive(Clone, Debug)]
pub struct OffsetSite {
    pub offset: u32,
    pub kind: SiteKind,
    /// True if `replace_kernel_text` remaps this site; false if the caller owns it.
    pub auto_fixed: bool,
    pub detail: String,
}

impl Cubin {
    /// All stored text offsets an edit must account for (`EDITING.md`).
    pub fn offset_sites(&self, kernel: &str) -> Vec<OffsetSite> {
        self.kernel(kernel)
            .map(|k| self.kernel_sites(&k, &self.elf.symbols()))
            .unwrap_or_default()
    }

    /// `offset_sites` of a looked-up kernel, given the parsed symbol table.
    fn kernel_sites(&self, k: &KernelInfo, symbols: &[Symbol]) -> Vec<OffsetSite> {
        let mut out = Vec::new();

        for (i, s) in symbols.iter().enumerate() {
            if usize::from(s.st_shndx) == k.text_section && s.st_value != 0 {
                if let Ok(offset) = u32::try_from(s.st_value) {
                    out.push(OffsetSite {
                        offset,
                        kind: SiteKind::Symbol,
                        auto_fixed: true,
                        detail: format!("symbol[{i}] {} st_value", self.elf.symbol_name(s)),
                    });
                }
            }
        }

        let mut has_indirect = false;
        if let Some(isec) = k.info_section {
            for (ei, e) in nvinfo::iter_raw(&self.elf.sections[isec].data)
                .map_while(std::result::Result::ok)
                .enumerate()
            {
                if e.attr == nvinfo::attr::INDIRECT_BRANCH_TARGETS {
                    has_indirect = true;
                }
                match nvinfo::offset_layout(e.attr) {
                    nvinfo::OffsetLayout::None => {}
                    nvinfo::OffsetLayout::Strided { stride, word } => {
                        let name = e.name(Namespace::Info);
                        let mut iter = e.u32_words();
                        let mut j = 0usize;
                        while let Some(v) = iter.next() {
                            if j % stride == word {
                                out.push(OffsetSite {
                                    offset: v,
                                    kind: SiteKind::NvInfoOffset,
                                    auto_fixed: true,
                                    detail: format!("{name}[entry {ei} word {j}]"),
                                });
                            }
                            j += 1;
                        }
                    }
                    nvinfo::OffsetLayout::IndirectBranchTargets => {
                        for (bi, b) in nvinfo::parse_indirect_branch_targets(e.payload)
                            .iter()
                            .enumerate()
                        {
                            out.push(OffsetSite {
                                offset: b.branch_offset,
                                kind: SiteKind::IndirectBranchSite,
                                auto_fixed: true,
                                detail: format!("INDIRECT_BRANCH_TARGETS[{bi}] branch"),
                            });
                            for (ti, t) in b.targets.iter().enumerate() {
                                out.push(OffsetSite {
                                    offset: *t,
                                    kind: SiteKind::IndirectBranchTarget,
                                    auto_fixed: true,
                                    detail: format!("INDIRECT_BRANCH_TARGETS[{bi}] target {ti}"),
                                });
                            }
                        }
                    }
                }
            }
        }

        if has_indirect {
            if let Some(c2) = k.const2_section {
                let data = &self.elf.sections[c2].data;
                for (i, c) in data.chunks_exact(4).enumerate() {
                    out.push(OffsetSite {
                        offset: u32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                        kind: SiteKind::JumpTableEntry,
                        auto_fixed: true,
                        detail: format!(
                            ".nv.constant2[{i}] (BRX jump-table word; regenerated from the BRX \
                             immediate)"
                        ),
                    });
                }
            }
        }

        for ri in 0..self.elf.sections.len() {
            let h = &self.elf.sections[ri].header;
            if h.sh_info as usize != k.text_section {
                continue;
            }
            if h.sh_type == elf::SHT_RELA {
                for (i, r) in self.elf.relas(ri).iter().enumerate() {
                    if let Ok(offset) = u32::try_from(r.r_offset) {
                        out.push(OffsetSite {
                            offset,
                            kind: SiteKind::Relocation,
                            auto_fixed: true,
                            detail: format!("{}[{i}] r_offset", self.elf.section_name_str(ri)),
                        });
                    }
                }
            } else if h.sh_type == elf::SHT_REL {
                for (i, r) in self.elf.rels(ri).iter().enumerate() {
                    if let Ok(offset) = u32::try_from(r.r_offset) {
                        out.push(OffsetSite {
                            offset,
                            kind: SiteKind::Relocation,
                            auto_fixed: true,
                            detail: format!("{}[{i}] r_offset", self.elf.section_name_str(ri)),
                        });
                    }
                }
            }
        }

        out
    }

    /// Only introduced diagnostics reject an edit; byte-identical input diagnostics belong to the compiler.
    pub fn introduced_diagnostics(&self, orig: &[u8]) -> Result<Vec<String>> {
        let mut w = self.validate();
        if !w.is_empty() {
            let baseline: HashSet<String> = Cubin::parse(orig)?.validate().into_iter().collect();
            w.retain(|x| !baseline.contains(x));
        }
        Ok(w)
    }

    /// Consistency diagnostics; an empty result is not an instruction-semantics proof.
    pub fn validate(&self) -> Vec<String> {
        let mut w = Vec::new();
        let kernels = self.kernels();
        let symbols = self.elf.symbols();
        let first: HashMap<&str, &KernelInfo> =
            kernels.iter().rev().map(|k| (k.name.as_str(), k)).collect();

        for k in &kernels {
            let tsize = self.elf.sections[k.text_section].data.len() as u64;
            for (i, s) in symbols.iter().enumerate() {
                if usize::from(s.st_shndx) == k.text_section && s.st_value > u64::from(u32::MAX) {
                    w.push(format!(
                        "kernel {}: symbol[{i}] {} st_value {:#x} overflows 32-bit offset model",
                        k.name,
                        self.elf.symbol_name(s),
                        s.st_value,
                    ));
                }
            }
            for ri in 0..self.elf.sections.len() {
                let h = &self.elf.sections[ri].header;
                if h.sh_info as usize != k.text_section {
                    continue;
                }
                if h.sh_type == elf::SHT_RELA {
                    for (i, r) in self.elf.relas(ri).into_iter().enumerate() {
                        if r.r_offset > u64::from(u32::MAX) {
                            w.push(format!(
                                "kernel {}: {}[{i}] r_offset {:#x} overflows 32-bit offset model",
                                k.name,
                                self.elf.section_name_str(ri),
                                r.r_offset,
                            ));
                        }
                    }
                } else if h.sh_type == elf::SHT_REL {
                    for (i, r) in self.elf.rels(ri).into_iter().enumerate() {
                        if r.r_offset > u64::from(u32::MAX) {
                            w.push(format!(
                                "kernel {}: {}[{i}] r_offset {:#x} overflows 32-bit offset model",
                                k.name,
                                self.elf.section_name_str(ri),
                                r.r_offset,
                            ));
                        }
                    }
                }
            }
            for site in self.kernel_sites(first[k.name.as_str()], &symbols) {
                if !site.auto_fixed || site.kind == SiteKind::JumpTableEntry {
                    continue;
                }
                if u64::from(site.offset) >= tsize {
                    w.push(format!(
                        "kernel {}: {} offset {:#x} is past text size {:#x}",
                        k.name, site.detail, site.offset, tsize
                    ));
                } else if !matches!(site.kind, SiteKind::Relocation) && site.offset % 16 != 0 {
                    w.push(format!(
                        "kernel {}: {} offset {:#x} is not 16-byte aligned",
                        k.name, site.detail, site.offset
                    ));
                }
            }
        }

        for (i, s) in symbols.iter().enumerate() {
            let idx = usize::from(s.st_shndx);
            if idx == 0 || idx >= self.elf.sections.len() {
                continue;
            }
            let sec = &self.elf.sections[idx].header;
            if sec.sh_type == elf::SHT_NOBITS {
                continue;
            }
            if s.st_value.saturating_add(s.st_size) > sec.sh_size {
                w.push(format!(
                    "symbol[{i}] {} ({:#x}+{:#x}) exceeds section {} size {:#x}",
                    self.elf.symbol_name(s),
                    s.st_value,
                    s.st_size,
                    self.elf.section_name_str(idx),
                    sec.sh_size
                ));
            }
        }

        if self.elf.section_count() != self.elf.sections.len() {
            w.push("e_shnum disagrees with section count".into());
        }
        if self.elf.segment_count() != self.elf.segments.len() {
            w.push("e_phnum disagrees with segment count".into());
        }
        let file_len = self.elf.file_len();
        for i in 0..self.elf.sections.len() {
            let s = &self.elf.sections[i].header;
            if s.is_nobits() || s.sh_type == elf::SHT_NULL || s.sh_size == 0 {
                continue;
            }
            if s.sh_offset.saturating_add(s.sh_size) > file_len {
                w.push(format!(
                    "section {} extends past end of file",
                    self.elf.section_name_str(i)
                ));
            }
        }

        if self.elf.seg_members.len() == self.elf.segments.len() {
            for (si, members) in self.elf.seg_members.iter().enumerate() {
                let Some(members) = members else { continue };
                let seg = &self.elf.segments[si];
                let (lo, hi) = (seg.p_offset, seg.p_offset.saturating_add(seg.p_memsz));
                for &m in members {
                    let Some(sec) = self.elf.sections.get(m) else {
                        continue;
                    };
                    let h = &sec.header;
                    let end = h.sh_offset.saturating_add(h.sh_size);
                    if h.sh_offset < lo || end > hi {
                        w.push(format!(
                            "section {} ({:#x}..{end:#x}) escaped its segment {si} ({lo:#x}..{hi:#x})",
                            self.elf.section_name_str(m),
                            h.sh_offset,
                        ));
                    }
                }
            }
        }

        w
    }
}
