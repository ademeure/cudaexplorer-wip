// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! Resource-usage metadata edits (`EIATTR_REGCOUNT`, `EIATTR_FRAME_SIZE`,
//! `EIATTR_MIN_STACK_SIZE`, `EIATTR_MAX_STACK_SIZE`, shared memory) and
//! `.nv.merc.nv.info` mirroring.

use crate::elf::Symbol;
use crate::nvinfo;

use super::{Cubin, Error, Result};

/// Assembler-proven resource counts; `None` preserves each existing driver allocation.
#[derive(Clone, Debug, Default)]
pub struct ResourceEdit {
    /// New register count (`EIATTR_REGCOUNT`). Wrong-low -> launch fails.
    pub regcount: Option<u32>,
    /// New static shared-memory size in bytes (`.nv.shared.<kernel>`).
    pub shared_bytes: Option<u64>,
    /// New stack frame size (`EIATTR_FRAME_SIZE`).
    pub frame_size: Option<u32>,
}

/// What [`Cubin::grow_frame_size`] did to one kernel's stack attributes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameGrowth {
    pub was: u32,
    pub frame_size: u32,
    pub min_stack_was: u32,
    pub min_stack_size: u32,
    pub max_stack_was: Option<u32>,
    pub max_stack_size: Option<u32>,
}

/// The 512 KiB per-thread local-memory limit.
pub const FRAME_SIZE_MAX: u32 = 512 * 1024;
/// Alignment multiple preserved by [`Cubin::grow_frame_size`].
pub const FRAME_GROW_ALIGN: u32 = 16;

impl Cubin {
    /// Update a pre-Hopper high-byte `sh_info` regcount only if already non-zero.
    pub(crate) fn sync_sh_info_regcount(&mut self, text_section: usize, regcount: u32) {
        let h = &mut self.elf.sections[text_section].header;
        if h.sh_info >> 24 != 0 {
            h.sh_info = (h.sh_info & 0x00ff_ffff) | ((regcount & 0xff) << 24);
        }
    }

    fn merc_symbol_index(&self, name: &str) -> Option<usize> {
        let si = self.elf.find_section(".nv.merc.symtab")?;
        let strtab_idx = usize::try_from(self.elf.sections[si].header.sh_link).ok()?;
        let strtab = self.elf.sections.get(strtab_idx)?;
        let data = &self.elf.sections[si].data;
        let target = name.as_bytes();
        (0..data.len() / Symbol::SIZE).find(|&i| {
            Symbol::parse(data, i * Symbol::SIZE)
                .ok()
                .is_some_and(|sym| {
                    let start = sym.st_name as usize;
                    strtab.data.get(start..).is_some_and(|tail| {
                        let len = tail.iter().position(|&c| c == 0).unwrap_or(tail.len());
                        &tail[..len] == target
                    })
                })
        })
    }

    fn validated_global_nvinfo(&self, kernel: &str) -> Result<(usize, Option<usize>)> {
        let gi = self
            .elf
            .find_section(".nv.info")
            .ok_or_else(|| Error::InvalidEdit {
                kernel: kernel.to_string(),
                reason: "no global .nv.info section".to_string(),
            })?;
        let merc = self.elf.find_section(".nv.merc.nv.info");
        for sec in std::iter::once(gi).chain(merc) {
            if nvinfo::parse_exact(&self.elf.sections[sec].data).is_err() {
                return Err(Error::InvalidEdit {
                    kernel: kernel.to_string(),
                    reason: format!(
                        "{} does not re-serialize to its own bytes (a truncated entry or an unknown format byte)",
                        self.elf.section_name_str(sec)
                    ),
                });
            }
        }
        Ok((gi, merc))
    }

    /// Refuse the first record of section `sec` (its parsed `entries`) for which `record_bytes(index,
    /// entry)` names a record size, when the record is not an `SVAL` list or its payload is not a whole
    /// multiple of that size.
    /// [`nvinfo::Entry::u32_list`] drops a ragged tail, so writing such a list back would silently
    /// shorten the record. nvcc writes whole words and records, so only crafted input refuses.
    pub(crate) fn refuse_ragged_record(
        &self,
        kernel: &str,
        sec: usize,
        entries: &[nvinfo::Entry],
        record_bytes: impl Fn(usize, &nvinfo::Entry) -> Option<usize>,
    ) -> Result<()> {
        let mut at = 0usize;
        for (i, e) in entries.iter().enumerate() {
            let here = at;
            let is_sval = e.fmt == nvinfo::EiFmt::Sval;
            at += 4 + if is_sval { e.payload.len() } else { 0 };
            let Some(unit) = record_bytes(i, e) else {
                continue;
            };
            if !is_sval {
                // A list attribute in a fixed-size form has no words to rewrite, and writing the
                // empty list back would replace its value with zeros.
                return Err(Error::InvalidEdit {
                    kernel: kernel.to_string(),
                    reason: format!(
                        "{} (section {sec}) holds {} ({:#04x}) at byte {here:#x} in a fixed-size form, \
                         not as a list of {unit}-byte records, so it cannot be rewritten; nothing written",
                        self.elf.section_name_str(sec),
                        e.name(self.nvinfo_namespace(sec)),
                        e.attr,
                    ),
                });
            }
            if unit == 0 || e.payload.len() % unit == 0 {
                continue;
            }
            return Err(Error::InvalidEdit {
                kernel: kernel.to_string(),
                reason: format!(
                    "{} (section {sec}) holds {} ({:#04x}) at byte {here:#x} with a {}-byte \
                     payload, not a whole number of {unit}-byte records, and rewriting it would \
                     drop its last {} bytes; nothing written",
                    self.elf.section_name_str(sec),
                    e.name(self.nvinfo_namespace(sec)),
                    e.attr,
                    e.payload.len(),
                    e.payload.len() % unit
                ),
            });
        }
        Ok(())
    }

    /// Apply `(attr, current_val) -> Result<Option<new_val>>` across `.nv.info`
    /// and (when present with a matching symbol) `.nv.merc.nv.info`. Every change is worked
    /// out, and a record that is not whole words refused, before either section is written.
    fn mirror_global_and_merc(
        &mut self,
        kernel: &str,
        gi: usize,
        sym_index: u32,
        merc: Option<(usize, u32)>,
        mut transform: impl FnMut(u8, u32) -> Result<Option<u32>>,
    ) -> Result<()> {
        let targets = [Some((gi, sym_index)), merc];
        let mut writes = Vec::new();
        for (sec, sym) in targets.into_iter().flatten() {
            let mut entries = self.nvinfo_entries(sec);
            let mut edited: Vec<(usize, Vec<u32>)> = Vec::new();
            for (i, e) in entries.iter().enumerate() {
                let mut v = e.u32_list();
                if v.len() >= 2 && v[0] == sym {
                    if let Some(next) = transform(e.attr, v[1])? {
                        if next != v[1] {
                            v[1] = next;
                            edited.push((i, v));
                        }
                    }
                }
            }
            if edited.is_empty() {
                continue;
            }
            // `edited` is in entry order, so a binary search keeps the check at n log n in the entries.
            self.refuse_ragged_record(kernel, sec, &entries, |i, _| {
                edited.binary_search_by_key(&i, |&(j, _)| j).is_ok().then_some(4)
            })?;
            for (i, v) in &edited {
                entries[*i].set_u32_list(v);
            }
            writes.push((sec, sym, entries));
        }
        for (sec, sym, entries) in writes {
            self.try_set_nvinfo_entries(sec, &entries)
                .map_err(|e| Error::InvalidEdit {
                    kernel: format!("sym[{sym}]"),
                    reason: e.to_string(),
                })?;
        }
        Ok(())
    }

    /// `apply`'s resource headers: set one attribute of one kernel in the global `.nv.info`.
    /// `apply` rewrites the SASS only, so the Mercury copy (`.nv.merc.nv.info`), which describes
    /// the Mercury code, is left as it was. Nothing is written when the value already matches; a
    /// write refuses a table the lenient parse cannot reproduce, because re-serializing it would
    /// drop the records it skipped.
    pub(crate) fn set_global_kernel_value_checked(
        &mut self,
        kernel: &str,
        sym_index: usize,
        attr: u8,
        value: u32,
    ) -> Result<()> {
        let Some(gi) = self.elf.find_section(".nv.info") else {
            return Ok(());
        };
        let sym = sym_index as u32;
        let changes = self.nvinfo_entries(gi).iter().any(|e| {
            let v = e.u32_list();
            e.attr == attr && v.len() >= 2 && v[0] == sym && v[1] != value
        });
        if !changes {
            return Ok(());
        }
        if nvinfo::parse_exact(&self.elf.sections[gi].data).is_err() {
            return Err(Error::InvalidEdit {
                kernel: kernel.to_string(),
                reason: ".nv.info does not re-serialize to its own bytes (a truncated entry or an \
unknown format byte)"
                    .to_string(),
            });
        }
        self.mirror_global_and_merc(kernel, gi, sym, None, |a, _| {
            Ok((a == attr).then_some(value))
        })
    }

    /// Set the driver's global `EIATTR_REGCOUNT` and return its old value.
    pub fn set_regcount(&mut self, kernel: &str, regcount: u32) -> Result<u32> {
        self.set_regcount_with(kernel, regcount, false)
    }

    /// Set `EIATTR_REGCOUNT`, allowing a caller-proven shrink when `allow_shrink` is true.
    pub fn set_regcount_with(
        &mut self,
        kernel: &str,
        regcount: u32,
        allow_shrink: bool,
    ) -> Result<u32> {
        self.require_editable()?;
        let k = self
            .kernel(kernel)
            .ok_or_else(|| Error::NoSuchKernel(kernel.to_string()))?;
        let was = k.regcount.ok_or_else(|| Error::InvalidEdit {
            kernel: kernel.to_string(),
            reason: "no EIATTR_REGCOUNT record for it in .nv.info".to_string(),
        })?;
        if !(1..=255).contains(&regcount) {
            return Err(Error::InvalidEdit {
                kernel: kernel.to_string(),
                reason: format!("a register count must be 1..=255, not {regcount}"),
            });
        }
        if regcount < was && !allow_shrink {
            return Err(Error::InvalidEdit {
                kernel: kernel.to_string(),
                reason: format!(
                    "{regcount} is below the current declared count {was} (code may use up to R{}); \
pass --allow-shrink (set_regcount_with) if the edit freed those registers",
                    was.saturating_sub(3)
                ),
            });
        }
        let (gi, merc) = self.validated_global_nvinfo(kernel)?;
        let merc_target = merc.and_then(|mi| self.merc_symbol_index(kernel).map(|s| (mi, s as u32)));
        self.mirror_global_and_merc(kernel, gi, k.sym_index as u32, merc_target, |attr, _| {
            Ok((attr == nvinfo::attr::REGCOUNT).then_some(regcount))
        })?;
        self.sync_sh_info_regcount(k.text_section, regcount);
        self.relayout();
        Ok(was)
    }

    /// Grow `EIATTR_FRAME_SIZE` and `EIATTR_MIN_STACK_SIZE` by `by` bytes,
    /// mirroring Mercury copies and clamping `EIATTR_MAX_STACK_SIZE` upward if needed.
    pub fn grow_frame_size(&mut self, kernel: &str, by: u32) -> Result<FrameGrowth> {
        self.require_editable()?;
        let invalid = |reason: String| Error::InvalidEdit {
            kernel: kernel.to_string(),
            reason,
        };
        let k = self
            .kernel(kernel)
            .ok_or_else(|| Error::NoSuchKernel(kernel.to_string()))?;
        let was = k.frame_size.ok_or_else(|| {
            invalid(
                "no EIATTR_FRAME_SIZE record for it in .nv.info: its frame cannot be read"
                    .to_string(),
            )
        })?;
        if !by.is_multiple_of(FRAME_GROW_ALIGN) {
            return Err(invalid(format!(
                "a frame grows by a multiple of {FRAME_GROW_ALIGN} bytes (its alignment class: \
ptxas addresses its own spills with STL.128 [R1+...]), not {by}"
            )));
        }
        let (gi, merc) = self.validated_global_nvinfo(kernel)?;
        let mut min_stack_was = None;
        let mut max_stack_was = None;
        for e in
            nvinfo::iter_raw(&self.elf.sections[gi].data).map_while(std::result::Result::ok)
        {
            if e.attr == nvinfo::attr::MIN_STACK_SIZE || e.attr == nvinfo::attr::MAX_STACK_SIZE {
                if let (Some(sym), Some(val)) = (e.u32_word(0), e.u32_word(1)) {
                    if sym == k.sym_index as u32 {
                        if e.attr == nvinfo::attr::MIN_STACK_SIZE {
                            min_stack_was.get_or_insert(val);
                        } else {
                            max_stack_was.get_or_insert(val);
                        }
                    }
                }
            }
        }
        let min_stack_was = min_stack_was.ok_or_else(|| {
            invalid(
                "no EIATTR_MIN_STACK_SIZE record for it in .nv.info: the stack it declares \
cannot be read, so a grown frame's backing would rest on nothing it declares"
                    .to_string(),
            )
        })?;
        let grown = |v: u32, what: &str| -> Result<u32> {
            v.checked_add(by)
                .filter(|&n| n <= FRAME_SIZE_MAX)
                .ok_or_else(|| {
                    invalid(format!(
                        "a {what} of {v} + {by} bytes is past the {FRAME_SIZE_MAX}-byte local \
memory a thread may have"
                    ))
                })
        };
        let now = grown(was, "frame")?;
        let min_stack_size = grown(min_stack_was, "stack")?;
        let max_stack_size = max_stack_was.map(|m| m.max(min_stack_size));
        if by == 0 {
            return Ok(FrameGrowth {
                was,
                frame_size: was,
                min_stack_was,
                min_stack_size: min_stack_was,
                max_stack_was,
                max_stack_size: max_stack_was,
            });
        }
        let merc_target = merc.and_then(|mi| self.merc_symbol_index(kernel).map(|s| (mi, s as u32)));
        self.transaction(|work| -> Result<()> {
            work.mirror_global_and_merc(kernel, gi, k.sym_index as u32, merc_target, |attr, cur| {
                match attr {
                    nvinfo::attr::FRAME_SIZE | nvinfo::attr::MIN_STACK_SIZE => {
                        Ok(Some(grown(cur, "record")?))
                    }
                    nvinfo::attr::MAX_STACK_SIZE => {
                        Ok((cur < min_stack_size).then_some(min_stack_size))
                    }
                    _ => Ok(None),
                }
            })?;
            work.relayout();
            if work.kernel(kernel).and_then(|k| k.frame_size) != Some(now) {
                return Err(invalid(format!(
                    "the frame record did not read back as {now} after the edit"
                )));
            }
            Ok(())
        })?;
        Ok(FrameGrowth {
            was,
            frame_size: now,
            min_stack_was,
            min_stack_size,
            max_stack_was,
            max_stack_size,
        })
    }
}
