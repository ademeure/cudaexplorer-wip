// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::io;

use crate::elf::{Elf, Rela, Segment};
use crate::fatbin;

use super::{io_err, map_elf_err, map_fatbin_err};

/// Follow registered FatbincWrapper.data_ptr, not section scanning.
/// After host growth, re-dump must find the appended payload through the repointed wrapper.
pub(super) fn host_fatbin_offsets(elf: &Elf, data: &[u8]) -> io::Result<Vec<u64>> {
    let mut offsets = Vec::new();
    let mut seen = HashSet::new();
    // Decoded on the first zero pointer, once, rather than once per wrapper.
    let mut addends: Option<HashMap<u64, u64>> = None;
    let wi = elf.find_section(".nvFatBinSegment").ok_or_else(|| {
        io_err("host has no .nvFatBinSegment wrapper section (unsupported layout)")
    })?;
    let seg_vaddr = elf.sections[wi].header.sh_addr;
    let bytes = &elf.sections[wi].data;
    // Built once, so each wrapper costs a binary search rather than a scan of every program header.
    let vaddr_map = VaddrMap::new(elf);
    let mut o = 0usize;
    while o + 24 <= bytes.len() {
        let Some(hdr_magic) = bytes.get(o..o + 4).and_then(|b| <[u8; 4]>::try_from(b).ok()) else {
            break;
        };
        let magic = u32::from_le_bytes(hdr_magic);
        if magic == fatbin::FATBINC_MAGIC {
            let Some(ptr_bytes) = bytes
                .get(o + 8..o + 16)
                .and_then(|b| <[u8; 8]>::try_from(b).ok())
            else {
                break;
            };
            let mut ptr = u64::from_le_bytes(ptr_bytes);
            if ptr == 0 {
                // PIE that stores 0 in-file and sets the pointer via a relative
                // relocation: read the addend at this field.
                if let Some(field_vaddr) = seg_vaddr.checked_add(o as u64 + 8) {
                    ptr = addends
                        .get_or_insert_with(|| reloc_addends(elf))
                        .get(&field_vaddr)
                        .copied()
                        .unwrap_or(0);
                }
            }
            if ptr != 0 {
                if let Some(off) = vaddr_map.offset(ptr) {
                    if (off as usize) < data.len()
                        && fatbin::is_fatbin(&data[off as usize..])
                        && seen.insert(off)
                    {
                        offsets.push(off);
                    }
                }
            }
        }
        o += 24;
    }
    if offsets.is_empty() {
        return Err(io_err(
            "no fatbins found (no FatbincWrapper.data_ptr resolved in .nvFatBinSegment)",
        ));
    }
    Ok(offsets)
}

/// Map a virtual address to a file offset using the program headers (works for
/// the appended grow segment too, which has no section header).
fn vaddr_to_offset(elf: &Elf, vaddr: u64) -> Option<u64> {
    for s in &elf.segments {
        if s.p_filesz > 0 {
            if let Some(end) = s.p_vaddr.checked_add(s.p_filesz) {
                if vaddr >= s.p_vaddr && vaddr < end {
                    return s.p_offset.checked_add(vaddr - s.p_vaddr);
                }
            }
        }
    }
    None
}

/// [`vaddr_to_offset`] for many addresses: the program headers are cut once into address ranges, each
/// owned by the first segment in table order whose file bytes cover it, so a lookup is a binary search
/// and gives the same answer as the scan, overlapping segments included.
struct VaddrMap {
    /// Sorted, distinct addresses where a segment's file bytes start or end.
    bounds: Vec<u64>,
    /// For `bounds[k]..bounds[k + 1]` (or past the last bound), the owning segment's
    /// `(p_vaddr, p_offset)`, or `None` when no segment covers it.
    owners: Vec<Option<(u64, u64)>>,
}

impl VaddrMap {
    fn new(elf: &Elf) -> VaddrMap {
        // (start, end, table index) of every segment `vaddr_to_offset` can match, by start.
        let mut spans: Vec<(u64, u64, usize)> = elf
            .segments
            .iter()
            .enumerate()
            .filter(|(_, s)| s.p_filesz > 0)
            .filter_map(|(i, s)| Some((s.p_vaddr, s.p_vaddr.checked_add(s.p_filesz)?, i)))
            .collect();
        spans.sort_unstable();
        let mut bounds: Vec<u64> = spans.iter().flat_map(|&(lo, hi, _)| [lo, hi]).collect();
        bounds.sort_unstable();
        bounds.dedup();

        // Sweep the bounds upwards, keeping the segments that started in a min-heap by table index.
        // One that has ended is dropped when it reaches the top, so the top is always the first
        // segment in table order that covers the range starting at the current bound.
        let mut active: BinaryHeap<Reverse<(usize, u64)>> = BinaryHeap::new();
        let mut next = 0usize;
        let mut owners = Vec::with_capacity(bounds.len());
        for &b in &bounds {
            while let Some(&(lo, hi, i)) = spans.get(next) {
                if lo > b {
                    break;
                }
                active.push(Reverse((i, hi)));
                next += 1;
            }
            while let Some(&Reverse((_, hi))) = active.peek() {
                if hi > b {
                    break;
                }
                active.pop();
            }
            owners.push(active.peek().map(|&Reverse((i, _))| {
                let s = &elf.segments[i];
                (s.p_vaddr, s.p_offset)
            }));
        }
        VaddrMap { bounds, owners }
    }

    fn offset(&self, vaddr: u64) -> Option<u64> {
        let k = self.bounds.partition_point(|&b| b <= vaddr).checked_sub(1)?;
        let (p_vaddr, p_offset) = self.owners[k]?;
        p_offset.checked_add(vaddr - p_vaddr)
    }
}

/// Each `.rela.dyn` relocation's addend by its `r_offset`. When several share an `r_offset` the first
/// in the table wins, as a linear search from the start would find it.
fn reloc_addends(elf: &Elf) -> HashMap<u64, u64> {
    let mut addends = HashMap::new();
    if let Some(rd) = elf.find_section(".rela.dyn") {
        for r in elf.relas(rd) {
            addends.entry(r.r_offset).or_insert(r.r_addend as u64);
        }
    }
    addends
}

/// Length of the fatbin at `off`, validated to fit within `data`.
pub(super) fn fatbin_span_len(data: &[u8], off: u64) -> io::Result<usize> {
    let start = usize::try_from(off).map_err(|_| io_err("fatbin offset overflows usize"))?;
    if start > data.len() {
        return Err(io_err("fatbin offset is past end of input"));
    }
    let len = fatbin::fatbin_size(&data[start..]).map_err(map_fatbin_err)?;
    if start.checked_add(len).is_none_or(|end| end > data.len()) {
        return Err(io_err("fatbin extends past end of input"));
    }
    Ok(len)
}

/// Append the resized fatbin and relocated program table in a new PT_LOAD; existing bytes do not shift.
/// Repoint only that wrapper's data_ptr and its matching PIE relative relocation.
/// The loader derives AT_PHDR from the PT_LOAD containing e_phoff, so appended phdrs remain loadable.
pub(super) fn place_grown_host_fatbin(
    input: &mut Vec<u8>,
    fatbin_offset: u64,
    grown_fb: &[u8],
) -> io::Result<()> {
    const PT_LOAD: u32 = 1;
    const PT_PHDR: u32 = 6;
    const PF_R: u32 = 4;
    const PAGE: u64 = 0x1000;

    // Raw patches require little-endian ELF64: EI_CLASS=2, EI_DATA=1.
    if input.len() < 64 || &input[..4] != b"\x7fELF" || input[4] != 2 || input[5] != 1 {
        return Err(io_err(
            "host growth requires a little-endian ELF64 host binary",
        ));
    }
    // Only relative relocation types are host-specific: x86-64 and AArch64 are supported; unknown hosts refuse.
    const EM_X86_64: u16 = 62;
    const EM_AARCH64: u16 = 183;
    const R_X86_64_RELATIVE: u32 = 8;
    const R_AARCH64_RELATIVE: u32 = 1027;
    let e_machine = u16::from_le_bytes([input[18], input[19]]);
    let r_relative = match e_machine {
        EM_X86_64 => R_X86_64_RELATIVE,
        EM_AARCH64 => R_AARCH64_RELATIVE,
        other => {
            return Err(io_err(format!(
                "growing a kernel in a host binary supports x86-64 and aarch64 \
                 hosts (e_machine={other}); same-length or shrinking edits work \
                 on any arch, or edit the raw fatbin/cubin"
            )))
        }
    };
    let elf = Elf::parse(input).map_err(map_elf_err)?;

    // Resolve through current segments, including payloads appended by an earlier grow.
    let old_fatbin_vaddr = offset_to_vaddr(&elf, fatbin_offset)
        .ok_or_else(|| io_err("fatbin offset is not covered by any segment"))?;

    // File and virtual placement must be independent: NOBITS tails may extend beyond EOF.
    // Both are page-aligned so p_vaddr and p_offset remain congruent modulo p_align.
    let region_file_off = align_u64(input.len() as u64, PAGE)?;
    let max_vaddr_end = elf.segments.iter().try_fold(0u64, |acc, s| {
        let end = s
            .p_vaddr
            .checked_add(s.p_memsz)
            .ok_or_else(|| io_err("segment p_vaddr + p_memsz overflows u64"))?;
        Ok::<u64, io::Error>(acc.max(end))
    })?;
    let region_vaddr = align_u64(max_vaddr_end, PAGE)?;
    let new_phnum = elf.segments.len() + 1;
    if new_phnum > u16::MAX as usize {
        return Err(io_err("too many program headers to grow"));
    }
    let phsz = (new_phnum * Segment::SIZE) as u64;
    let fatbin_in_region = align_u64(phsz, 8)?;
    let new_fatbin_vaddr = region_vaddr
        .checked_add(fatbin_in_region)
        .ok_or_else(|| io_err("new fatbin vaddr overflows u64"))?;
    let region_size = fatbin_in_region
        .checked_add(grown_fb.len() as u64)
        .ok_or_else(|| io_err("grown region size overflows u64"))?;

    // Build the relocated program-header table: every original segment, with
    // PT_PHDR repointed to the new table, then the new PT_LOAD last.
    let mut phdrs = vec![0u8; new_phnum * Segment::SIZE];
    for (i, seg) in elf.segments.iter().enumerate() {
        let mut s = seg.clone();
        if s.p_type == PT_PHDR {
            s.p_offset = region_file_off;
            s.p_vaddr = region_vaddr;
            s.p_paddr = region_vaddr;
            s.p_filesz = phsz;
            s.p_memsz = phsz;
        }
        s.write(&mut phdrs[i * Segment::SIZE..(i + 1) * Segment::SIZE]);
    }
    let new_seg = Segment {
        p_type: PT_LOAD,
        p_flags: PF_R,
        p_offset: region_file_off,
        p_vaddr: region_vaddr,
        p_paddr: region_vaddr,
        p_filesz: region_size,
        p_memsz: region_size,
        p_align: PAGE,
    };
    let last = (new_phnum - 1) * Segment::SIZE;
    new_seg.write(&mut phdrs[last..last + Segment::SIZE]);

    // Update the exact wrapper field and matching dynamic relocation, not unrelated equal-valued words.
    repoint_fatbin_pointer(input, &elf, old_fatbin_vaddr, new_fatbin_vaddr, r_relative)?;

    // Append at the file offset: [relocated phdrs] then, 8-aligned, [grown
    // fatbin]. (All file positions use region_file_off, never region_vaddr.)
    input.resize(region_file_off as usize, 0);
    input.extend_from_slice(&phdrs);
    input.resize((region_file_off + fatbin_in_region) as usize, 0);
    input.extend_from_slice(grown_fb);

    // Patch the ELF header: e_phoff (file offset 32) and e_phnum (offset 56).
    input[32..40].copy_from_slice(&region_file_off.to_le_bytes());
    input[56..58].copy_from_slice(&(new_phnum as u16).to_le_bytes());
    Ok(())
}

/// The 8-byte word at file offset `p`, or None when it does not lie wholly inside `input`.
fn word_at(input: &mut [u8], p: u64) -> Option<&mut [u8]> {
    let start = usize::try_from(p).ok()?;
    let end = start.checked_add(8)?;
    input.get_mut(start..end)
}

/// Only data_ptr at +8 of magic-identified 24-byte wrappers is changed.
/// Update its exact relative relocation and in-file pointer for PIE, only the pointer otherwise.
/// Equal addresses in unrelated words/relocations must remain untouched.
fn repoint_fatbin_pointer(
    input: &mut [u8],
    elf: &Elf,
    old_vaddr: u64,
    new_vaddr: u64,
    r_relative: u32,
) -> io::Result<()> {
    let Some(wi) = elf.find_section(".nvFatBinSegment") else {
        return Err(io_err("host has no .nvFatBinSegment wrapper"));
    };
    let seg_vaddr = elf.sections[wi].header.sh_addr;
    let wbytes = &elf.sections[wi].data;
    // Virtual addresses of every wrapper's data_ptr field (wrapper start + 8).
    let mut dataptr_vaddrs = HashSet::new();
    let mut o = 0usize;
    while o + 24 <= wbytes.len() {
        if wbytes
            .get(o..o + 4)
            .and_then(|b| <[u8; 4]>::try_from(b).ok())
            .map(u32::from_le_bytes)
            == Some(fatbin::FATBINC_MAGIC)
        {
            let vaddr = seg_vaddr
                .checked_add(o as u64 + 8)
                .ok_or_else(|| io_err("wrapper data_ptr vaddr overflows u64"))?;
            dataptr_vaddrs.insert(vaddr);
        }
        o += 24;
    }

    let mut patched = false;
    // PIE: the relative relocation that targets a data_ptr field and resolves to
    // the old fatbin address.
    if let Some(rd) = elf.find_section(".rela.dyn") {
        let base = elf.sections[rd].header.sh_offset as usize;
        for (j, r) in elf.relas(rd).into_iter().enumerate() {
            if r.r_type == r_relative
                && r.r_addend as u64 == old_vaddr
                && dataptr_vaddrs.contains(&r.r_offset)
            {
                let aoff = base + j * Rela::SIZE + 16;
                input[aoff..aoff + 8].copy_from_slice(&new_vaddr.to_le_bytes());
                // a field a crafted segment maps past the file (or to an offset near u64::MAX) is
                // left alone, as one past the end always was
                if let Some(field) = vaddr_to_offset(elf, r.r_offset).and_then(|p| word_at(input, p))
                {
                    field.copy_from_slice(&new_vaddr.to_le_bytes());
                }
                patched = true;
            }
        }
    }
    // Non-PIE: patch the raw data_ptr word that holds the old address.
    if !patched {
        for &fv in &dataptr_vaddrs {
            if let Some(field) = vaddr_to_offset(elf, fv).and_then(|p| word_at(input, p)) {
                if u64::from_le_bytes((&*field).try_into().unwrap()) == old_vaddr {
                    field.copy_from_slice(&new_vaddr.to_le_bytes());
                    patched = true;
                }
            }
        }
    }
    if !patched {
        return Err(io_err(
            "could not find the wrapper data_ptr to repoint; host growth aborted",
        ));
    }
    Ok(())
}

/// Map a file offset to a virtual address using the program headers (inverse of
/// [`vaddr_to_offset`]).
fn offset_to_vaddr(elf: &Elf, off: u64) -> Option<u64> {
    for s in &elf.segments {
        if s.p_filesz > 0 {
            if let Some(end) = s.p_offset.checked_add(s.p_filesz) {
                if off >= s.p_offset && off < end {
                    return s.p_vaddr.checked_add(off - s.p_offset);
                }
            }
        }
    }
    None
}

#[inline]
fn align_u64(v: u64, a: u64) -> io::Result<u64> {
    if a == 0 {
        return Ok(v);
    }
    v.div_ceil(a)
        .checked_mul(a)
        .ok_or_else(|| io_err("aligned offset overflows u64"))
}

#[cfg(test)]
mod host_fatbin_tests {
    use super::super::dump::{find_cubins, MAX_SPAN_WALK_PER_INPUT_BYTE};
    use super::super::manifest::InputKind;
    use super::{host_fatbin_offsets, repoint_fatbin_pointer, vaddr_to_offset, VaddrMap};
    use crate::elf::{Elf, Segment};
    use crate::fatbin;
    use std::time::{Duration, Instant};

    /// Where `host_image` puts its blob: after the ELF header and two program headers.
    const BLOB_OFF: usize = 64 + 2 * 56;

    fn put(b: &mut [u8], off: usize, bytes: &[u8]) {
        b[off..off + bytes.len()].copy_from_slice(bytes);
    }

    fn wrappers_off(blob_len: usize) -> usize {
        (BLOB_OFF + blob_len + 7) & !7
    }

    /// The address of wrapper `i`'s data pointer in a `host_image` whose blob is `blob_len` bytes.
    fn pointer_field(blob_len: usize, i: usize) -> u64 {
        (wrappers_off(blob_len) + 24 * i + 8) as u64
    }

    /// An x86-64 PIE mapped at vaddr == file offset: `blob` at BLOB_OFF, then `.nvFatBinSegment` with one
    /// wrapper per `(magic, data_ptr)`, `.rela.dyn` with one R_X86_64_RELATIVE per `(r_offset, r_addend)`,
    /// `.shstrtab` and the section headers.
    fn host_image(blob: &[u8], wrappers: &[(u32, u64)], relas: &[(u64, u64)]) -> Vec<u8> {
        let names = b"\0.nvFatBinSegment\0.rela.dyn\0.shstrtab\0";
        let wrap_off = wrappers_off(blob.len());
        let rela_off = wrap_off + 24 * wrappers.len();
        let shstr_off = rela_off + 24 * relas.len();
        let shoff = (shstr_off + names.len() + 7) & !7;
        let total = shoff + 4 * 64;
        let mut b = vec![0u8; total];

        put(&mut b, 0, b"\x7fELF\x02\x01\x01");
        put(&mut b, 16, &3u16.to_le_bytes()); // ET_DYN
        put(&mut b, 18, &62u16.to_le_bytes()); // EM_X86_64
        put(&mut b, 20, &1u32.to_le_bytes());
        put(&mut b, 32, &64u64.to_le_bytes()); // e_phoff
        put(&mut b, 40, &(shoff as u64).to_le_bytes());
        put(&mut b, 52, &64u16.to_le_bytes());
        put(&mut b, 54, &56u16.to_le_bytes());
        put(&mut b, 56, &2u16.to_le_bytes()); // e_phnum
        put(&mut b, 58, &64u16.to_le_bytes());
        put(&mut b, 60, &4u16.to_le_bytes()); // e_shnum
        put(&mut b, 62, &3u16.to_le_bytes()); // e_shstrndx

        // PT_PHDR, then one PT_LOAD over the whole file.
        let phdrs = [(6u32, 64u64, 112u64), (1, 0, total as u64)];
        for (i, (p_type, off, size)) in phdrs.into_iter().enumerate() {
            let ph = 64 + 56 * i;
            put(&mut b, ph, &p_type.to_le_bytes());
            put(&mut b, ph + 4, &4u32.to_le_bytes()); // PF_R
            for field in [8, 16, 24] {
                put(&mut b, ph + field, &off.to_le_bytes()); // p_offset, p_vaddr, p_paddr
            }
            put(&mut b, ph + 32, &size.to_le_bytes());
            put(&mut b, ph + 40, &size.to_le_bytes());
        }

        put(&mut b, BLOB_OFF, blob);
        for (i, &(magic, ptr)) in wrappers.iter().enumerate() {
            let w = wrap_off + 24 * i;
            put(&mut b, w, &magic.to_le_bytes());
            put(&mut b, w + 4, &1u32.to_le_bytes());
            put(&mut b, w + 8, &ptr.to_le_bytes());
        }
        for (i, &(r_offset, r_addend)) in relas.iter().enumerate() {
            let r = rela_off + 24 * i;
            put(&mut b, r, &r_offset.to_le_bytes());
            put(&mut b, r + 8, &8u64.to_le_bytes()); // R_X86_64_RELATIVE, symbol 0
            put(&mut b, r + 16, &r_addend.to_le_bytes());
        }
        put(&mut b, shstr_off, names);

        // NULL, .nvFatBinSegment (PROGBITS), .rela.dyn (RELA), .shstrtab (STRTAB).
        let sections = [
            (1u32, 1u32, wrap_off, 24 * wrappers.len()),
            (18, 4, rela_off, 24 * relas.len()),
            (28, 3, shstr_off, names.len()),
        ];
        for (i, (name, sh_type, off, size)) in sections.into_iter().enumerate() {
            let sh = shoff + 64 * (i + 1);
            put(&mut b, sh, &name.to_le_bytes());
            put(&mut b, sh + 4, &sh_type.to_le_bytes());
            put(&mut b, sh + 16, &(off as u64).to_le_bytes()); // sh_addr
            put(&mut b, sh + 24, &(off as u64).to_le_bytes()); // sh_offset
            put(&mut b, sh + 32, &(size as u64).to_le_bytes());
        }
        b
    }

    /// The search before the fix: a fresh decode and linear search of `.rela.dyn` per zero pointer, and a
    /// linear search of the offsets found so far per fatbin.
    fn reference_offsets(elf: &Elf, data: &[u8]) -> Vec<u64> {
        let wi = elf.find_section(".nvFatBinSegment").unwrap();
        let seg_vaddr = elf.sections[wi].header.sh_addr;
        let mut offsets = Vec::new();
        for (i, w) in elf.sections[wi].data.chunks_exact(24).enumerate() {
            if u32::from_le_bytes(w[..4].try_into().unwrap()) != fatbin::FATBINC_MAGIC {
                continue;
            }
            let mut ptr = u64::from_le_bytes(w[8..16].try_into().unwrap());
            if ptr == 0 {
                let field = seg_vaddr + 24 * i as u64 + 8;
                ptr = elf
                    .find_section(".rela.dyn")
                    .and_then(|rd| elf.relas(rd).into_iter().find(|r| r.r_offset == field))
                    .map_or(0, |r| r.r_addend as u64);
            }
            if ptr == 0 {
                continue;
            }
            if let Some(off) = vaddr_to_offset(elf, ptr) {
                if (off as usize) < data.len()
                    && fatbin::is_fatbin(&data[off as usize..])
                    && !offsets.contains(&off)
                {
                    offsets.push(off);
                }
            }
        }
        offsets
    }

    /// Every way a wrapper can resolve or be skipped gives the same offsets, in the same order, as the
    /// search before the fix: the first of two relocations at one field wins, and repeats are dropped.
    #[test]
    fn host_fatbin_offsets_match_the_linear_search() {
        // Slots 0 to 3 start with the fatbin magic; slot 4 does not.
        let mut blob = vec![0u8; 5 * 16];
        for k in 0..4 {
            put(&mut blob, 16 * k, &fatbin::FATBIN_MAGIC.to_le_bytes());
        }
        let slot = |k: usize| (BLOB_OFF + 16 * k) as u64;
        let field = |i: usize| pointer_field(blob.len(), i);
        let magic = fatbin::FATBINC_MAGIC;
        // Wrapper 0 points at slot 2 directly, 1 is set by a relocation to slot 0, 2 has no relocation,
        // 3 is not a wrapper, 4 points where there is no fatbin, 5 has two relocations and the first
        // (slot 1) wins, 6 repeats slot 2, 7 is set outside every segment, 8 is set to slot 3, 9 is set
        // to 0, and 10 is set to slot 0 again.
        let wrappers = [
            (magic, slot(2)),
            (magic, 0),
            (magic, 0),
            (0x1234, slot(1)),
            (magic, slot(4)),
            (magic, 0),
            (magic, slot(2)),
            (magic, 0),
            (magic, 0),
            (magic, 0),
            (magic, 0),
        ];
        let relas = [
            (field(8), slot(3)),
            (field(5), slot(1)),
            (0x10, slot(2)),
            (field(1), slot(0)),
            (field(5), slot(3)),
            (field(7), 0x7fff_0000_0000),
            (field(9), 0),
            (field(10), slot(0)),
        ];
        let img = host_image(&blob, &wrappers, &relas);
        let elf = Elf::parse(&img).unwrap();
        let offsets = host_fatbin_offsets(&elf, &img).unwrap();
        assert_eq!(offsets, vec![slot(2), slot(0), slot(1), slot(3)]);
        assert_eq!(offsets, reference_offsets(&elf, &img));
    }

    /// 40,000 zero pointers, each set by its own relocation and each naming its own fatbin. The search
    /// before the fix decoded all of `.rela.dyn` per pointer (1.6e9 relocation reads) and searched the
    /// offsets found so far per fatbin (8e8 compares), seconds of work; one pass takes milliseconds.
    #[test]
    fn many_zero_pointers_resolve_in_linear_time() {
        let n = 40_000usize;
        let mut blob = vec![0u8; 16 * n];
        for k in 0..n {
            put(&mut blob, 16 * k, &fatbin::FATBIN_MAGIC.to_le_bytes());
        }
        let wrappers = vec![(fatbin::FATBINC_MAGIC, 0u64); n];
        // In reverse, so a linear search from the start walks most of the table.
        let relas: Vec<(u64, u64)> = (0..n)
            .rev()
            .map(|i| (pointer_field(blob.len(), i), (BLOB_OFF + 16 * i) as u64))
            .collect();
        let img = host_image(&blob, &wrappers, &relas);
        let elf = Elf::parse(&img).unwrap();

        let start = Instant::now();
        let offsets = host_fatbin_offsets(&elf, &img).unwrap();
        let elapsed = start.elapsed();

        let expected: Vec<u64> = (0..n).map(|i| (BLOB_OFF + 16 * i) as u64).collect();
        assert!(
            offsets == expected,
            "{} offsets, first difference at {:?}",
            offsets.len(),
            offsets.iter().zip(&expected).position(|(a, b)| a != b)
        );
        assert!(elapsed < Duration::from_secs(2), "took {elapsed:?}");
    }

    /// 600,000 wrappers over 65,534 program headers, whose one real PT_LOAD comes last. Before the fix
    /// each wrapper scanned every program header (3.9e10 checks, minutes of work); one sort and a binary
    /// search per wrapper take milliseconds.
    #[test]
    fn many_wrappers_over_many_program_headers_resolve_in_log_time() {
        let (wrappers, phnum) = (600_000usize, 65_534usize);
        let mut blob = vec![0u8; 16];
        put(&mut blob, 0, &fatbin::FATBIN_MAGIC.to_le_bytes());
        let mut img = host_image(
            &blob,
            &vec![(fatbin::FATBINC_MAGIC, BLOB_OFF as u64); wrappers],
            &[],
        );
        let total = img.len() as u64;
        // Move the program header table to the end of the file and fill it: one-byte PT_LOADs far above
        // the image, then the PT_LOAD over the whole image last.
        let phoff = (img.len() + 7) & !7;
        img.resize(phoff + 56 * phnum, 0);
        put(&mut img, 32, &(phoff as u64).to_le_bytes()); // e_phoff
        put(&mut img, 56, &(phnum as u16).to_le_bytes()); // e_phnum
        for k in 0..phnum {
            let (vaddr, size) = if k + 1 < phnum {
                ((1u64 << 40) + 16 * k as u64, 1u64)
            } else {
                (0, total)
            };
            let ph = phoff + 56 * k;
            put(&mut img, ph, &1u32.to_le_bytes()); // PT_LOAD
            put(&mut img, ph + 4, &4u32.to_le_bytes()); // PF_R
            for field in [8, 16, 24] {
                put(&mut img, ph + field, &vaddr.to_le_bytes()); // p_offset, p_vaddr, p_paddr
            }
            put(&mut img, ph + 32, &size.to_le_bytes());
            put(&mut img, ph + 40, &size.to_le_bytes());
        }
        let elf = Elf::parse(&img).unwrap();
        assert_eq!(elf.segments.len(), phnum);

        let start = Instant::now();
        let offsets = host_fatbin_offsets(&elf, &img).unwrap();
        let elapsed = start.elapsed();
        assert_eq!(offsets, vec![BLOB_OFF as u64]);
        assert!(elapsed < Duration::from_secs(2), "took {elapsed:?}");
    }

    /// The lookup built once answers as the scan per address does, wherever segments overlap, share a
    /// start or an end, hold no file bytes, end past u64::MAX or map past the end of u64.
    #[test]
    fn vaddr_map_matches_the_scan_over_overlapping_segments() {
        let seg = |vaddr: u64, filesz: u64, offset: u64| Segment {
            p_type: 1,
            p_flags: 4,
            p_offset: offset,
            p_vaddr: vaddr,
            p_paddr: vaddr,
            p_filesz: filesz,
            p_memsz: filesz,
            p_align: 1,
        };
        let mut blob = vec![0u8; 16];
        put(&mut blob, 0, &fatbin::FATBIN_MAGIC.to_le_bytes());
        let img = host_image(&blob, &[(fatbin::FATBINC_MAGIC, BLOB_OFF as u64)], &[]);
        let mut elf = Elf::parse(&img).unwrap();
        elf.segments = vec![
            seg(0x2000, 0x1000, 0x100),
            seg(0x1000, 0x4000, 0x9000), // covers the first, which still wins inside it
            seg(0x2800, 0x100, 0x5),     // inside both, never the first to cover
            seg(0x1000, 0x10, 0x7),      // shares a start with an earlier, wider one
            seg(0x6000, 0, 0x1),         // no file bytes
            seg(0x5000, 0x2000, 0x3000), // starts where the second ends
            seg(0x5800, 0x100, 0x11),
            seg(u64::MAX - 4, 0x10, 0x1), // end overflows, never matched
            seg(u64::MAX - 0x20, 0x10, u64::MAX - 2), // offset overflows inside it
            seg(0x7000, 0x1000, 0x40),   // starts where the sixth ends
        ];
        let map = VaddrMap::new(&elf);
        let mut probes = vec![0, 1, u64::MAX - 1, u64::MAX];
        for s in &elf.segments {
            for edge in [s.p_vaddr, s.p_vaddr.wrapping_add(s.p_filesz)] {
                probes.extend([
                    edge.wrapping_sub(1),
                    edge,
                    edge.wrapping_add(1),
                    edge.wrapping_add(0x80),
                ]);
            }
        }
        for v in probes {
            assert_eq!(map.offset(v), vaddr_to_offset(&elf, v), "vaddr {v:#x}");
        }
    }

    /// A crafted first segment maps the wrapper's data_ptr field to file offset u64::MAX - 3, so the
    /// in-file word lies past the file and `p + 8` wraps. Main and the branch sliced with the wrapped end
    /// and panicked during host growth; the field is now left alone, as any field past the end was, and
    /// the relocation's addend is still repointed.
    #[test]
    fn a_data_ptr_mapped_past_the_file_is_left_alone() {
        let mut blob = vec![0u8; 16];
        put(&mut blob, 0, &fatbin::FATBIN_MAGIC.to_le_bytes());
        let (old, new) = (BLOB_OFF as u64, 0x9000u64);
        let field = pointer_field(blob.len(), 0);
        let mut img = host_image(&blob, &[(fatbin::FATBINC_MAGIC, 0)], &[(field, old)]);
        // The first program header becomes an 8-byte segment over the field, at offset u64::MAX - 3.
        put(&mut img, 64, &1u32.to_le_bytes()); // PT_LOAD
        put(&mut img, 64 + 8, &(u64::MAX - 3).to_le_bytes()); // p_offset
        put(&mut img, 64 + 16, &field.to_le_bytes()); // p_vaddr
        put(&mut img, 64 + 32, &8u64.to_le_bytes()); // p_filesz
        let elf = Elf::parse(&img).unwrap();
        assert_eq!(vaddr_to_offset(&elf, field), Some(u64::MAX - 3));

        let mut out = img.clone();
        repoint_fatbin_pointer(&mut out, &elf, old, new, 8).unwrap();
        let rela_dyn = elf.find_section(".rela.dyn").unwrap();
        let addend_at = elf.sections[rela_dyn].header.sh_offset as usize + 16;
        assert_eq!(out[addend_at..addend_at + 8], new.to_le_bytes());
        let changed = (0..out.len()).filter(|&i| out[i] != img[i]).count();
        assert!(changed <= 8, "{changed} bytes changed");
    }

    /// Nested fatbin headers can share one entry list. Each header's fatbin passes the decode ceiling on
    /// its own, so the host binary charges them all to its own ceiling before decoding any.
    #[test]
    fn nested_fatbins_share_the_host_binary_decode_ceiling() {
        // One zstd ELF entry declaring the whole per-entry ceiling from 4 bytes that do not decode.
        let declared = fatbin::ENTRY_CEILING;
        let mut entry = vec![0u8; 0x40 + 8];
        put(&mut entry, 0, &fatbin::FATBIN_KIND_ELF.to_le_bytes());
        put(&mut entry, 4, &0x40u32.to_le_bytes()); // header_size
        put(&mut entry, 8, &8u32.to_le_bytes()); // padded_payload_size
        put(&mut entry, 0x10, &4u32.to_le_bytes()); // compressed_size
        put(&mut entry, 0x28, &fatbin::FLAG_COMPRESS_ZSTD.to_le_bytes());
        put(&mut entry, 0x38, &declared.to_le_bytes()); // uncompressed_size
        put(&mut entry, 0x40, b"tiny");
        // One header per 16 bytes, one more than the input ceiling holds entries of this size, each with a
        // header_size that reaches the one shared entry list after the last header.
        let headers = (fatbin::DECODE_CEILING / fatbin::ENTRY_CEILING) as usize + 1;
        let list_at = 16 * headers;
        let mut blob = vec![0u8; list_at];
        for k in 0..headers {
            let at = 16 * k;
            put(&mut blob, at, &fatbin::FATBIN_MAGIC.to_le_bytes());
            put(&mut blob, at + 4, &1u16.to_le_bytes());
            put(&mut blob, at + 6, &((list_at - at) as u16).to_le_bytes());
            put(&mut blob, at + 8, &(entry.len() as u64).to_le_bytes()); // fat_size
        }
        blob.extend_from_slice(&entry);
        let a = BLOB_OFF as u64;
        let magic = fatbin::FATBINC_MAGIC;

        // Alone, the first header is within both ceilings and reaches the decoder, which refuses the
        // bytes having reserved nothing for the 4 GiB its entry claims.
        let one = host_image(&blob, &[(magic, a)], &[]);
        let err = find_cubins(&one, InputKind::HostElf)
            .err()
            .expect("refused")
            .to_string();
        assert!(err.contains("decompress failed") && err.contains("entry 0"), "{err}");
        // The entry's offsets are inside its fatbin, so the refusal names where that fatbin starts.
        assert!(err.contains(&format!("fatbin at file offset {a:#x}")), "{err}");

        // All of them together declare 68 GiB from a few hundred bytes, past the input's ceiling.
        let wrappers: Vec<(u32, u64)> = (0..headers).map(|k| (magic, a + 16 * k as u64)).collect();
        let all = host_image(&blob, &wrappers, &[]);
        let err = find_cubins(&all, InputKind::HostElf)
            .err()
            .expect("refused")
            .to_string();
        assert!(err.contains("64 GiB decode ceiling"), "{err}");
    }

    /// Two fatbins whose second holds an entry declaring a byte past the 4 GiB per-entry ceiling. Each
    /// fatbin's entries are checked against that ceiling with the binary's total, before any decodes, so
    /// the second is refused by name; the first, which would fail to decode, is never decoded.
    #[test]
    fn an_oversized_entry_in_a_later_fatbin_is_refused_before_any_decode() {
        let zstd_entry = |declared: u64| {
            let mut entry = vec![0u8; 0x40 + 8];
            put(&mut entry, 0, &fatbin::FATBIN_KIND_ELF.to_le_bytes());
            put(&mut entry, 4, &0x40u32.to_le_bytes()); // header_size
            put(&mut entry, 8, &8u32.to_le_bytes()); // padded_payload_size
            put(&mut entry, 0x10, &4u32.to_le_bytes()); // compressed_size
            put(&mut entry, 0x28, &fatbin::FLAG_COMPRESS_ZSTD.to_le_bytes());
            put(&mut entry, 0x38, &declared.to_le_bytes()); // uncompressed_size
            put(&mut entry, 0x40, b"tiny");
            entry
        };
        let mut blob = Vec::new();
        for declared in [1u64 << 30, fatbin::ENTRY_CEILING + 1] {
            let entry = zstd_entry(declared);
            let at = blob.len();
            blob.resize(at + 16, 0);
            put(&mut blob, at, &fatbin::FATBIN_MAGIC.to_le_bytes());
            put(&mut blob, at + 4, &1u16.to_le_bytes());
            put(&mut blob, at + 6, &16u16.to_le_bytes());
            put(&mut blob, at + 8, &(entry.len() as u64).to_le_bytes()); // fat_size
            blob.extend_from_slice(&entry);
        }
        let (a, b) = (BLOB_OFF as u64, BLOB_OFF as u64 + 16 + 0x48);
        let magic = fatbin::FATBINC_MAGIC;
        let img = host_image(&blob, &[(magic, a), (magic, b)], &[]);
        let err = find_cubins(&img, InputKind::HostElf)
            .err()
            .expect("refused")
            .to_string();
        assert!(
            err.contains("4 GiB per-entry ceiling")
                && err.contains(&format!("fatbin at file offset {b:#x}")),
            "{err}"
        );
    }

    /// 4,095 nested fatbin headers, 16 bytes apart, all list the same 5,000 empty PTX entries. No entry
    /// keeps a payload, so a payload-only charge is zero, yet each header walks the whole 320 KB list:
    /// 1.3 GB of walking from a 480 KB binary. Each fatbin's span is charged, so the walk is refused.
    #[test]
    fn nested_fatbins_over_one_empty_entry_list_are_charged_their_walk() {
        let (headers, entries) = (4095usize, 5000usize);
        let list_at = 16 * headers; // header_size runs from 65,520 down to 16, within its u16
        let mut entry = vec![0u8; 0x40];
        put(&mut entry, 0, &fatbin::FATBIN_KIND_PTX.to_le_bytes());
        put(&mut entry, 4, &0x40u32.to_le_bytes()); // header_size, and no payload
        let list = entry.repeat(entries);
        let mut blob = vec![0u8; list_at];
        let mut wrappers = Vec::new();
        for i in 0..headers {
            let at = 16 * i;
            put(&mut blob, at, &fatbin::FATBIN_MAGIC.to_le_bytes());
            put(&mut blob, at + 4, &1u16.to_le_bytes());
            put(&mut blob, at + 6, &((list_at - at) as u16).to_le_bytes());
            put(&mut blob, at + 8, &(list.len() as u64).to_le_bytes()); // fat_size
            wrappers.push((fatbin::FATBINC_MAGIC, (BLOB_OFF + at) as u64));
        }
        blob.extend_from_slice(&list);

        let img = host_image(&blob, &wrappers, &[]);
        assert!(((headers * list.len()) as u64) > img.len() as u64 * MAX_SPAN_WALK_PER_INPUT_BYTE);
        let err = find_cubins(&img, InputKind::HostElf)
            .err()
            .expect("refused")
            .to_string();
        assert!(
            err.contains("the fatbin spans to walk") && err.contains("bytes per input byte"),
            "{err}"
        );

        // One of those headers alone walks the list once and finds no cubins, as before.
        let one = host_image(&blob, &wrappers[..1], &[]);
        assert!(find_cubins(&one, InputKind::HostElf).unwrap().is_empty());
    }
}
