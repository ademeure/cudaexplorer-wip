// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! Section/segment packing and `SHN_XINDEX`-aware header updates.

use std::collections::HashMap;

use crate::elf;

use super::Cubin;

#[inline]
fn align_up(v: u64, align: u64) -> u64 {
    if align <= 1 {
        v
    } else {
        v.div_ceil(align).saturating_mul(align)
    }
}

impl Cubin {
    /// Pack sections in index order/alignment (`NOBITS` consumes no file space),
    /// place the 8-aligned section table and program header table, and update
    /// segment extents and extended section/program header counts.
    pub fn relayout(&mut self) {
        let seg_members = if self.elf.seg_members.len() == self.elf.segments.len() {
            self.elf.seg_members.clone()
        } else {
            self.elf.recompute_seg_members()
        };

        let orig_offsets: Vec<u64> = self
            .elf
            .sections
            .iter()
            .map(|s| s.header.sh_offset)
            .collect();
        // Sections that shared a file offset at parse time keep sharing one slot (Mercury bank
        // aliases, NOBITS/PROGBITS pairs, and an empty section with the section after it). Two
        // kinds get a slot of their own: a section added since the parse (offset 0, so several
        // added ones are never stacked), and a file-backed section that was empty at parse time
        // and holds bytes now, which would otherwise overwrite its old neighbour. Every
        // other section is placed as before, so an edit that fills no empty section keeps its bytes.
        let own_slot: Vec<bool> = self
            .elf
            .sections
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let filled = !s.header.is_nobits() && s.orig_size == 0 && s.header.sh_size > 0;
                i > 0 && (orig_offsets[i] == 0 || filled)
            })
            .collect();
        let mut group_align: HashMap<u64, u64> = HashMap::new();
        for (i, s) in self.elf.sections.iter().enumerate() {
            if own_slot[i] {
                continue;
            }
            let a = group_align.entry(orig_offsets[i]).or_insert(1);
            *a = (*a).max(s.header.sh_addralign.max(1));
        }

        // One slot per offset group: where it starts, which sections took it so far, whether one of
        // them has file bytes, and whether a section filled out of this group has since been placed
        // over the slot while it held no bytes. Such a slot moves past the filled section, with the
        // empty members it already holds, when its next member comes, so the two never overlap.
        struct Slot {
            off: u64,
            members: Vec<usize>,
            has_bytes: bool,
            overrun: bool,
        }
        let mut slots: HashMap<u64, Slot> = HashMap::new();
        let mut cursor: u64 = elf::ElfHeader::SIZE as u64;
        self.elf.sections[0].header.sh_offset = 0;
        for i in 1..self.elf.sections.len() {
            let key = orig_offsets[i];
            let header = &self.elf.sections[i].header;
            let own_align = header.sh_addralign.max(1);
            // An SHT_NULL header's size means nothing and try_to_bytes writes no body for it, so it
            // counts as 0 here; a real one has size 0, so its placement is as before.
            let file_size = if header.is_nobits() || header.sh_type == elf::SHT_NULL {
                0
            } else {
                header.sh_size
            };
            let off = if own_slot[i] {
                if let Some(slot) = slots.get_mut(&key) {
                    slot.overrun |= !slot.has_bytes;
                }
                align_up(cursor, own_align)
            } else if let Some(slot) = slots.get_mut(&key) {
                if slot.overrun {
                    slot.off = align_up(cursor, group_align[&key]);
                    slot.overrun = false;
                    for &j in &slot.members {
                        self.elf.sections[j].header.sh_offset = slot.off;
                    }
                }
                slot.members.push(i);
                slot.has_bytes |= file_size > 0;
                slot.off
            } else {
                let off = align_up(cursor, group_align[&key]);
                slots.insert(
                    key,
                    Slot {
                        off,
                        members: vec![i],
                        has_bytes: file_size > 0,
                        overrun: false,
                    },
                );
                off
            };
            self.elf.sections[i].header.sh_offset = off;
            cursor = cursor.max(off.saturating_add(file_size));
        }

        let shnum = self.elf.sections.len();
        let phnum = self.elf.segments.len();

        let e_shoff = align_up(cursor, 8);
        self.elf.header.e_shoff = e_shoff;
        if shnum >= usize::from(elf::SHN_LORESERVE) {
            self.elf.header.e_shnum = 0;
            if let Some(s0) = self.elf.sections.first_mut() {
                s0.header.sh_size = shnum as u64;
            }
        } else {
            self.elf.header.e_shnum = shnum as u16;
            if let Some(s0) = self.elf.sections.first_mut() {
                if s0.header.sh_type == elf::SHT_NULL {
                    s0.header.sh_size = 0;
                }
            }
        }

        let shdr_table_bytes = (shnum as u64).saturating_mul(elf::SectionHeader::SIZE as u64);
        let e_phoff = e_shoff.saturating_add(shdr_table_bytes);
        self.elf.header.e_phoff = if phnum == 0 { 0 } else { e_phoff };

        if phnum >= usize::from(elf::PN_XNUM) {
            self.elf.header.e_phnum = elf::PN_XNUM;
            if let Some(s0) = self.elf.sections.first_mut() {
                s0.header.sh_info = u32::try_from(phnum).unwrap_or(u32::MAX);
            }
        } else {
            self.elf.header.e_phnum = phnum as u16;
            if let Some(s0) = self.elf.sections.first_mut() {
                if s0.header.sh_type == elf::SHT_NULL {
                    s0.header.sh_info = 0;
                }
            }
        }

        let new_phoff = self.elf.header.e_phoff;
        let phdr_bytes = (phnum as u64).saturating_mul(elf::Segment::SIZE as u64);
        for (si, seg) in self.elf.segments.iter_mut().enumerate() {
            match &seg_members[si] {
                None => {
                    seg.p_offset = new_phoff;
                    seg.p_filesz = phdr_bytes;
                    seg.p_memsz = phdr_bytes;
                }
                Some(members) if !members.is_empty() => {
                    let orig_offset = seg.p_offset;
                    let orig_filesz = seg.p_filesz;
                    let orig_memsz = seg.p_memsz;
                    let mut min_off = u64::MAX;
                    let mut max_file_end = 0u64;
                    let mut max_mem_end = 0u64;
                    let mut min_nobits_off = u64::MAX;
                    let mut orig_min_nobits_off = u64::MAX;
                    let mut has_file = false;
                    for &m in members {
                        let Some(sec) = self.elf.sections.get(m) else {
                            continue;
                        };
                        let h = &sec.header;
                        min_off = min_off.min(h.sh_offset);
                        max_mem_end = max_mem_end.max(h.sh_offset.saturating_add(h.sh_size));
                        if h.is_nobits() {
                            min_nobits_off = min_nobits_off.min(h.sh_offset);
                            orig_min_nobits_off = orig_min_nobits_off.min(orig_offsets[m]);
                        } else {
                            has_file = true;
                            max_file_end = max_file_end.max(h.sh_offset.saturating_add(h.sh_size));
                        }
                    }
                    seg.p_offset = min_off;
                    if has_file {
                        let file_window_reached_nobits = orig_min_nobits_off != u64::MAX
                            && orig_offset.saturating_add(orig_filesz) >= orig_min_nobits_off;
                        if file_window_reached_nobits {
                            max_file_end = max_file_end.max(min_nobits_off);
                        }
                        seg.p_filesz = max_file_end.saturating_sub(min_off);
                        seg.p_memsz = seg
                            .p_filesz
                            .saturating_add(orig_memsz.saturating_sub(orig_filesz))
                            .max(max_mem_end.saturating_sub(min_off));
                    } else {
                        seg.p_filesz = orig_filesz;
                        seg.p_memsz = orig_memsz;
                    }
                }
                Some(_) => {}
            }
        }
    }
}
