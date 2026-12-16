//! Minimal pure-Rust little-endian ELF64 reader for CUDA `.cubin` images.

use serde::{Deserialize, Serialize};
use thiserror::Error;

const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_PROGBITS: u32 = 1;
const STO_CUDA_ENTRY: u8 = 0x10;

/// Bits outside the `[105..126)` control word on normal instructions.
const NON_CTRL_MASK_NORMAL: u128 = !(((1u128 << 21) - 1) << 105);
/// Bits outside the `[105..122)` control word on DEPBAR instructions (preserves `[122..126)`).
const NON_CTRL_MASK_DEPBAR: u128 = !(((1u128 << 17) - 1) << 105);

#[derive(Debug, Error)]
pub enum ElfError {
    #[error("buffer too small for ELF64 header")]
    TooShort,
    #[error("invalid ELF magic")]
    BadMagic,
    #[error("unsupported ELF class/endianness (expected 64-bit little-endian)")]
    UnsupportedFormat,
    #[error("out-of-bounds section header or string table in ELF64")]
    OutOfBounds,
    #[error("kernel words do not match any authenticated ELF text section")]
    WordsMismatch,
    #[error("kernel words ambiguously match multiple ELF text sections: {matches:?}")]
    AmbiguousTextSection { matches: Vec<String> },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ElfKernelInfo {
    pub entry_name: String,
    pub text_offset: u64,
    pub text_size: u64,
    pub jump_targets: Vec<(u64, Vec<u64>)>,
}

#[inline]
fn slice_range(b: &[u8], off: usize, len: usize) -> Result<&[u8], ElfError> {
    let end = off.checked_add(len).ok_or(ElfError::OutOfBounds)?;
    b.get(off..end).ok_or(ElfError::OutOfBounds)
}

#[inline]
fn u16_le(b: &[u8], off: usize) -> Result<u16, ElfError> {
    slice_range(b, off, 2)?
        .try_into()
        .map(u16::from_le_bytes)
        .map_err(|_| ElfError::OutOfBounds)
}

#[inline]
fn u32_le(b: &[u8], off: usize) -> Result<u32, ElfError> {
    slice_range(b, off, 4)?
        .try_into()
        .map(u32::from_le_bytes)
        .map_err(|_| ElfError::OutOfBounds)
}

#[inline]
fn u64_le(b: &[u8], off: usize) -> Result<u64, ElfError> {
    slice_range(b, off, 8)?
        .try_into()
        .map(u64::from_le_bytes)
        .map_err(|_| ElfError::OutOfBounds)
}

#[inline]
fn u64_to_usize(v: u64) -> Result<usize, ElfError> {
    usize::try_from(v).map_err(|_| ElfError::OutOfBounds)
}

fn cstr(tab: &[u8], off: usize) -> Result<&str, ElfError> {
    let tail = tab.get(off..).ok_or(ElfError::OutOfBounds)?;
    let end = tail.iter().position(|&c| c == 0).unwrap_or(tail.len());
    Ok(std::str::from_utf8(&tail[..end]).unwrap_or(""))
}

/// Parse NVIDIA `.nv.info.<entry>` for authenticated `EIATTR_INDIRECT_BRANCH_TARGETS` (`fmt=4, attr=0x34`).
/// Returns `None` if any record length, alignment, or target offset is malformed/out of range for `text_size`.
fn parse_nv_info_indirect_branches_checked(sec: &[u8], text_size: u64) -> Option<Vec<(u64, Vec<u64>)>> {
    const EIFMT_SVAL: u8 = 4;
    const EIATTR_INDIRECT_BRANCH_TARGETS: u8 = 0x34;
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 4 <= sec.len() {
        let fmt = sec[pos];
        let attr = sec[pos + 1];
        let val = u16::from_le_bytes([sec[pos + 2], sec[pos + 3]]) as usize;
        pos += 4;
        match fmt {
            // the attribute in any other framing is malformed, as regflow/brtargets.py:90-92 refuses it
            1..=3 if attr == EIATTR_INDIRECT_BRANCH_TARGETS => return None,
            1..=3 => {}
            EIFMT_SVAL => {
                if pos + val > sec.len() {
                    return None;
                }
                let pay = &sec[pos..pos + val];
                pos += val;
                if attr == EIATTR_INDIRECT_BRANCH_TARGETS {
                    let mut p = 0usize;
                    while p + 12 <= pay.len() {
                        // a u64 offset (brtargets.py's `<QI` head): set high bits name no row
                        let branch_off = u64::from_le_bytes(pay[p..p + 8].try_into().ok()?);
                        let count = u32::from_le_bytes([
                            pay[p + 8],
                            pay[p + 9],
                            pay[p + 10],
                            pay[p + 11],
                        ]) as usize;
                        p += 12;
                        // A second record for one branch is malformed, within an attribute or across two, as
                        // regflow/brtargets.py refuses it; merging the records would let two different maps compare
                        // equal once canonicalized.
                        if count == 0
                            || count > 4096
                            || branch_off >= text_size
                            || (branch_off & 0xF) != 0
                            || out.iter().any(|(b, _): &(u64, Vec<u64>)| *b == branch_off)
                        {
                            return None;
                        }
                        let need = count.checked_mul(4)?;
                        if p + need > pay.len() {
                            return None;
                        }
                        let mut targets = Vec::with_capacity(count);
                        for k in 0..count {
                            let off = p + k * 4;
                            let t = u32::from_le_bytes([
                                pay[off],
                                pay[off + 1],
                                pay[off + 2],
                                pay[off + 3],
                            ]) as u64;
                            if t >= text_size || (t & 0xF) != 0 {
                                return None;
                            }
                            targets.push(t);
                        }
                        p += need;
                        out.push((branch_off, targets));
                    }
                    if p != pay.len() {
                        return None;
                    }
                }
            }
            _ => return None,
        }
    }
    // trailing bytes desync the framing (brtargets.py:100-101)
    (pos == sec.len()).then_some(out)
}

#[cfg(test)]
fn parse_nv_info_indirect_branches(sec: &[u8], text_size: u64) -> Vec<(u64, Vec<u64>)> {
    parse_nv_info_indirect_branches_checked(sec, text_size).unwrap_or_default()
}

/// Authenticate a cubin ELF64 image with exact 128-bit instruction equality.
pub fn parse_and_authenticate_cubin(
    elf_bytes: &[u8],
    words: &[u128],
) -> Result<ElfKernelInfo, ElfError> {
    parse_and_authenticate_cubin_masked(elf_bytes, words, None)
}

/// Authenticate a cubin ELF64 image, optionally masking control bits (`[105..126)` on normal rows,
/// `[105..122)` on DEPBAR rows) when authenticating newly synthesized schedules against the input cubin (L26).
pub fn parse_and_authenticate_cubin_masked(
    elf_bytes: &[u8],
    words: &[u128],
    is_depbar: Option<&[bool]>,
) -> Result<ElfKernelInfo, ElfError> {
    if let Some(deps) = is_depbar {
        if deps.len() != words.len() {
            return Err(ElfError::WordsMismatch);
        }
    }
    if elf_bytes.len() < 64 {
        return Err(ElfError::TooShort);
    }
    if elf_bytes[0..4] != ELF_MAGIC {
        return Err(ElfError::BadMagic);
    }
    if elf_bytes[4] != ELFCLASS64 || elf_bytes[5] != ELFDATA2LSB {
        return Err(ElfError::UnsupportedFormat);
    }

    let e_shoff = u64_to_usize(u64_le(elf_bytes, 40)?)?;
    let e_shentsize = u16_le(elf_bytes, 58)? as usize;
    let e_shnum = u16_le(elf_bytes, 60)? as usize;
    let e_shstrndx = u16_le(elf_bytes, 62)? as usize;
    if e_shentsize < 64 || e_shnum == 0 || e_shstrndx >= e_shnum {
        return Err(ElfError::OutOfBounds);
    }
    let sh_bytes = e_shentsize.checked_mul(e_shnum).ok_or(ElfError::OutOfBounds)?;
    let sh_end = e_shoff.checked_add(sh_bytes).ok_or(ElfError::OutOfBounds)?;
    if sh_end > elf_bytes.len() {
        return Err(ElfError::OutOfBounds);
    }

    struct Shdr<'a> {
        name: &'a str,
        sh_type: u32,
        sh_offset: usize,
        sh_size: usize,
        sh_link: usize,
        sh_info: usize,
        sh_entsize: usize,
    }

    let shstr_hdr = e_shstrndx
        .checked_mul(e_shentsize)
        .and_then(|d| e_shoff.checked_add(d))
        .ok_or(ElfError::OutOfBounds)?;
    let shstr_off = u64_to_usize(u64_le(elf_bytes, shstr_hdr + 24)?)?;
    let shstr_sz = u64_to_usize(u64_le(elf_bytes, shstr_hdr + 32)?)?;
    let shstr = slice_range(elf_bytes, shstr_off, shstr_sz)?;

    let mut sections = Vec::with_capacity(e_shnum);
    for i in 0..e_shnum {
        let base = e_shoff + i * e_shentsize;
        let name_off = u32_le(elf_bytes, base)? as usize;
        let sh_type = u32_le(elf_bytes, base + 4)?;
        let sh_offset = u64_to_usize(u64_le(elf_bytes, base + 24)?)?;
        let sh_size = u64_to_usize(u64_le(elf_bytes, base + 32)?)?;
        let sh_link = u32_le(elf_bytes, base + 40)? as usize;
        let sh_info = u32_le(elf_bytes, base + 44)? as usize;
        let sh_entsize = u64_to_usize(u64_le(elf_bytes, base + 56)?)?;
        sections.push(Shdr {
            name: cstr(shstr, name_off)?,
            sh_type,
            sh_offset,
            sh_size,
            sh_link,
            sh_info,
            sh_entsize,
        });
    }

    let want_bytes = words.len().checked_mul(16).ok_or(ElfError::OutOfBounds)?;

    // Authenticate supplied words against matching `.text.*` section(s).
    // Refuse if more than one `.text.*` section matches the masked words, so `.nv.info.<entry>` is unambiguous.
    let mut matches: Vec<(usize, u64, u64, String)> = Vec::new();
    for (sec_idx, sec) in sections.iter().enumerate() {
        if sec.sh_type == SHT_PROGBITS && sec.name.starts_with(".text.") && sec.sh_size == want_bytes {
            let bytes = slice_range(elf_bytes, sec.sh_offset, sec.sh_size)?;
            let mut eq = true;
            for (idx, &w) in words.iter().enumerate() {
                let b = &bytes[idx * 16..(idx + 1) * 16];
                let raw = u128::from_le_bytes(b.try_into().map_err(|_| ElfError::OutOfBounds)?);
                let ok = if let Some(deps) = is_depbar {
                    let mask = if deps[idx] {
                        NON_CTRL_MASK_DEPBAR
                    } else {
                        NON_CTRL_MASK_NORMAL
                    };
                    (raw & mask) == (w & mask)
                } else {
                    raw == w
                };
                if !ok {
                    eq = false;
                    break;
                }
            }
            if eq {
                let kname = sec.name.strip_prefix(".text.").unwrap_or(sec.name).to_string();
                matches.push((sec_idx, sec.sh_offset as u64, sec.sh_size as u64, kname));
            }
        }
    }

    if matches.is_empty() {
        return Err(ElfError::WordsMismatch);
    }

    // The entry symbols on each matched section and the `.nv.info.*` sections that describe it, found in one walk, so
    // a cubin of many identical template kernels resolves each match by lookup rather than walking every symbol and
    // section again per match (that made a call quadratic in the kernels, and
    // `fill_cubin`, which calls once per kernel, cubic). The walk reads the same bytes in the same order as before, so
    // a malformed symbol table refuses with the same error. Names are told apart through a set, so one malformed section
    // with thousands of entry names costs no comparison of each name with all the others.
    let mut entries_on: ahash::AHashMap<usize, Vec<String>> =
        matches.iter().map(|m| (m.0, Vec::new())).collect();
    let mut entry_seen: ahash::AHashSet<(usize, &str)> = ahash::AHashSet::new();
    let mut infos_on: ahash::AHashMap<usize, Vec<usize>> = matches.iter().map(|m| (m.0, Vec::new())).collect();
    for sec in &sections {
        if sec.sh_type != SHT_SYMTAB || sec.sh_entsize < 24 || sec.sh_link >= sections.len() {
            continue;
        }
        let str_sec = &sections[sec.sh_link];
        let strtab = slice_range(elf_bytes, str_sec.sh_offset, str_sec.sh_size)?;
        let _ = slice_range(elf_bytes, sec.sh_offset, sec.sh_size)?;
        let nsyms = sec.sh_size / sec.sh_entsize;
        for si in 0..nsyms {
            let sym_off = si.checked_mul(sec.sh_entsize).ok_or(ElfError::OutOfBounds)?;
            let off = sec.sh_offset.checked_add(sym_off).ok_or(ElfError::OutOfBounds)?;
            let st_name = u32_le(elf_bytes, off)? as usize;
            let st_other = *elf_bytes.get(off + 5).ok_or(ElfError::OutOfBounds)?;
            let st_shndx = u16_le(elf_bytes, off + 6)? as usize;
            if (st_other & STO_CUDA_ENTRY) != 0 {
                let sname = cstr(strtab, st_name)?;
                if let Some(names) = entries_on.get_mut(&st_shndx) {
                    if entry_seen.insert((st_shndx, sname)) {
                        names.push(sname.to_string());
                    }
                }
            }
        }
    }
    for (i, sec) in sections.iter().enumerate() {
        if sec.name.starts_with(".nv.info.") {
            if let Some(infos) = infos_on.get_mut(&sec.sh_info) {
                infos.push(i);
            }
        }
    }

    let canonical_jump_targets = |raw: &[(u64, Vec<u64>)]| -> std::collections::BTreeMap<u64, std::collections::BTreeSet<u64>> {
        let mut map: std::collections::BTreeMap<u64, std::collections::BTreeSet<u64>> = std::collections::BTreeMap::new();
        for (br_off, tgts) in raw {
            map.entry(*br_off).or_default().extend(tgts.iter().copied());
        }
        map
    };

    // Collect authenticated entry_name and indirect `jump_targets` for one matched `.text.*` section.
    let resolve_match = |matched_sec_idx: usize,
                         text_offset: u64,
                         text_size: u64,
                         fallback_name: String|
     -> Result<(ElfKernelInfo, bool), ElfError> {
        let by_shndx = &entries_on[&matched_sec_idx];
        if by_shndx.len() > 1 {
            return Err(ElfError::AmbiguousTextSection { matches: by_shndx.clone() });
        }

        // Bind `.nv.info.*` strictly via `sh_info == matched_sec_idx` (mirroring `regflow/brtargets.py`).
        const SHT_NOBITS: u32 = 8;
        // A section with no entry symbol on it takes the name its `.text.` section gives.
        let resolved_entry_name = by_shndx.first().cloned().unwrap_or(fallback_name);
        let info_secs: Vec<&Shdr<'_>> = infos_on[&matched_sec_idx].iter().map(|&i| &sections[i]).collect();
        if info_secs.len() > 1 {
            return Err(ElfError::AmbiguousTextSection {
                matches: vec![resolved_entry_name],
            });
        }
        let mut info_poisoned = false;
        let jump_targets = if let Some(&sec) = info_secs.first() {
            if sec.sh_type == SHT_NOBITS {
                info_poisoned = true;
                Vec::new()
            } else {
                let bytes = slice_range(elf_bytes, sec.sh_offset, sec.sh_size)?;
                match parse_nv_info_indirect_branches_checked(bytes, text_size) {
                    Some(jt) => jt,
                    None => {
                        info_poisoned = true;
                        Vec::new()
                    }
                }
            }
        } else {
            Vec::new()
        };

        Ok((
            ElfKernelInfo {
                entry_name: resolved_entry_name,
                text_offset,
                text_size,
                jump_targets,
            },
            info_poisoned,
        ))
    };

    if matches.len() == 1 {
        let (sec_idx, off, sz, name) = matches.pop().unwrap();
        let (info, _poisoned) = resolve_match(sec_idx, off, sz, name)?;
        return Ok(info);
    }

    // Multiple `.text.*` sections share identical masked opcode+operand words (template instantiations).
    // Permit authentication when every matching section has distinct entry names, unpoisoned `.nv.info`,
    // and identical canonical indirect jump targets; fail closed with `AmbiguousTextSection` otherwise.
    let match_names: Vec<String> = matches.iter().map(|(_, _, _, n)| n.clone()).collect();
    let mut resolved = Vec::with_capacity(matches.len());
    for (sec_idx, off, sz, name) in matches {
        let (info, poisoned) = resolve_match(sec_idx, off, sz, name)?;
        if poisoned {
            return Err(ElfError::AmbiguousTextSection { matches: match_names });
        }
        resolved.push(info);
    }
    let unique_names: ahash::AHashSet<&str> = resolved.iter().map(|r| r.entry_name.as_str()).collect();
    if unique_names.len() != resolved.len() {
        return Err(ElfError::AmbiguousTextSection { matches: match_names });
    }
    let first_canon = canonical_jump_targets(&resolved[0].jump_targets);
    if resolved
        .iter()
        .all(|info| canonical_jump_targets(&info.jump_targets) == first_canon)
    {
        return Ok(resolved.into_iter().next().unwrap());
    }
    Err(ElfError::AmbiguousTextSection { matches: match_names })
}

#[cfg(test)]
mod tests {
    use super::parse_nv_info_indirect_branches;

    #[test]
    fn nv_info_indirect_branches_valid_and_fail_closed() {
        let mut sec = Vec::new();
        // Leading fmt=1, fmt=2, fmt=3 4-byte records without payloads.
        sec.extend_from_slice(&[1, 0x05, 0x00, 0x00]);
        sec.extend_from_slice(&[2, 0x11, 0x01, 0x00]);
        sec.extend_from_slice(&[3, 0x12, 0x34, 0x00]);
        // fmt=4, attr=0x34 (EIATTR_INDIRECT_BRANCH_TARGETS), val=20 bytes: branch_off=0x20, count=2, targets=[0x40, 0x80].
        sec.extend_from_slice(&[4, 0x34, 20, 0]);
        sec.extend_from_slice(&0x20u32.to_le_bytes());
        sec.extend_from_slice(&0u32.to_le_bytes());
        sec.extend_from_slice(&2u32.to_le_bytes());
        sec.extend_from_slice(&0x40u32.to_le_bytes());
        sec.extend_from_slice(&0x80u32.to_le_bytes());
        assert_eq!(parse_nv_info_indirect_branches(&sec, 0x200), vec![(0x20, vec![0x40, 0x80])]);

        // Unaligned target -> fail closed.
        let mut bad_align = sec.clone();
        let align_len = bad_align.len();
        bad_align[align_len - 4..].copy_from_slice(&0x84u32.to_le_bytes());
        assert!(parse_nv_info_indirect_branches(&bad_align, 0x200).is_empty());

        // Target >= text_size -> fail closed.
        assert!(parse_nv_info_indirect_branches(&sec, 0x80).is_empty());

        // Count == 0 -> fail closed.
        let mut bad_count = sec.clone();
        let len = bad_count.len();
        bad_count[len - 12..len - 8].copy_from_slice(&0u32.to_le_bytes());
        assert!(parse_nv_info_indirect_branches(&bad_count[..len - 8], 0x200).is_empty());

        // Truncated SVAL payload -> fail closed.
        assert!(parse_nv_info_indirect_branches(&sec[..sec.len() - 1], 0x200).is_empty());

        // As regflow/brtargets.py refuses: high bits in the u64 branch offset, the attribute in a framing other than
        // SVAL, and 1-3 trailing bytes all fail closed.
        let mut high_off = sec.clone();
        high_off[20..24].copy_from_slice(&1u32.to_le_bytes());
        assert!(parse_nv_info_indirect_branches(&high_off, 0x200).is_empty(), "branch offset 0x1_0000_0020");
        let mut nval_attr = vec![3, 0x34, 0, 0];
        nval_attr.extend_from_slice(&sec);
        assert!(parse_nv_info_indirect_branches(&nval_attr, 0x200).is_empty(), "attr 0x34 outside SVAL");
        let mut trailing = sec.clone();
        trailing.extend_from_slice(&[0, 0]);
        assert!(parse_nv_info_indirect_branches(&trailing, 0x200).is_empty(), "two trailing bytes");

        // Unknown fmt byte -> fail closed.
        let mut bad_fmt = sec;
        bad_fmt.extend_from_slice(&[9, 0x01, 0x00, 0x00]);
        assert!(parse_nv_info_indirect_branches(&bad_fmt, 0x200).is_empty());
    }

    #[test]
    fn identical_duplicate_text_sections_authenticate_iff_jump_targets_match() {
        use super::{parse_and_authenticate_cubin_masked, ElfError};
        let build_elf = |with_mismatch_info: bool| -> Vec<u8> {
            // Two `.text.k1` / `.text.k2` sections with identical 16-byte word, plus `.shstrtab`, `.nv.info.k1`, `.nv.info.k2`.
            let word = 0x1234_u128.to_le_bytes();
            let shstrtab = b"\0.shstrtab\0.text.k1\0.text.k2\0.nv.info.k1\0.nv.info.k2\0";
            let info1: [u8; 4] = [1, 0x05, 0x00, 0x00];
            let mut info2 = Vec::from(&info1[..]);
            if with_mismatch_info {
                // EIATTR_INDIRECT_BRANCH_TARGETS on k2 only -> differs from k1!
                info2.extend_from_slice(&[4, 0x34, 16, 0]);
                info2.extend_from_slice(&0u32.to_le_bytes());
                info2.extend_from_slice(&0u32.to_le_bytes());
                info2.extend_from_slice(&1u32.to_le_bytes());
                info2.extend_from_slice(&0u32.to_le_bytes());
            }
            let eh_sz = 64usize;
            let off_str = eh_sz;
            let off_t1 = off_str + shstrtab.len();
            let off_t2 = off_t1 + 16;
            let off_i1 = off_t2 + 16;
            let off_i2 = off_i1 + info1.len();
            let sh_off = off_i2 + info2.len();

            let mut elf = vec![0u8; sh_off + 6 * 64];
            elf[0..4].copy_from_slice(b"\x7fELF");
            elf[4] = 2; // ELFCLASS64
            elf[5] = 1; // ELFDATA2LSB
            elf[16..18].copy_from_slice(&2u16.to_le_bytes());
            elf[18..20].copy_from_slice(&190u16.to_le_bytes()); // EM_CUDA
            elf[40..48].copy_from_slice(&(sh_off as u64).to_le_bytes());
            elf[58..60].copy_from_slice(&64u16.to_le_bytes());
            elf[60..62].copy_from_slice(&6u16.to_le_bytes());
            elf[62..64].copy_from_slice(&1u16.to_le_bytes());
            elf[off_str..off_str + shstrtab.len()].copy_from_slice(shstrtab);
            elf[off_t1..off_t1 + 16].copy_from_slice(&word);
            elf[off_t2..off_t2 + 16].copy_from_slice(&word);
            elf[off_i1..off_i1 + info1.len()].copy_from_slice(&info1);
            elf[off_i2..off_i2 + info2.len()].copy_from_slice(&info2);
            let find_nm = |s: &[u8]| shstrtab.windows(s.len()).position(|w| w == s).unwrap() as u32;
            let mut put_sh = |idx: usize, sh_name: u32, sh_type: u32, off: usize, sz: usize, info: u32| {
                let p = sh_off + idx * 64;
                elf[p..p + 4].copy_from_slice(&sh_name.to_le_bytes());
                elf[p + 4..p + 8].copy_from_slice(&sh_type.to_le_bytes());
                elf[p + 24..p + 32].copy_from_slice(&(off as u64).to_le_bytes());
                elf[p + 32..p + 40].copy_from_slice(&(sz as u64).to_le_bytes());
                elf[p + 44..p + 48].copy_from_slice(&info.to_le_bytes());
            };
            put_sh(1, find_nm(b".shstrtab\0"), 3, off_str, shstrtab.len(), 0);
            put_sh(2, find_nm(b".text.k1\0"), 1, off_t1, 16, 0);
            put_sh(3, find_nm(b".text.k2\0"), 1, off_t2, 16, 0);
            put_sh(4, find_nm(b".nv.info.k1\0"), 1, off_i1, info1.len(), 2);
            put_sh(5, find_nm(b".nv.info.k2\0"), 1, off_i2, info2.len(), 3);
            elf
        };
        let words = [0x1234_u128];
        let info_ok = parse_and_authenticate_cubin_masked(&build_elf(false), &words, None)
            .expect("identical jump_targets must authenticate");
        assert!(info_ok.jump_targets.is_empty());
        let err = parse_and_authenticate_cubin_masked(&build_elf(true), &words, None)
            .expect_err("differing jump_targets must refuse");
        assert!(matches!(err, ElfError::AmbiguousTextSection { .. }), "got {err:?}");
    }

    #[test]
    fn duplicate_entry_names_refuse_and_reordered_jump_targets_authenticate() {
        use super::{parse_and_authenticate_cubin_masked, ElfError};

        let encode_nv_info_entries = |entries: &[(u32, &[u32])]| -> Vec<u8> {
            let mut out = Vec::new();
            for &(br_off, tgts) in entries {
                let sz = (12 + 4 * tgts.len()) as u16;
                out.push(4);
                out.push(0x34);
                out.extend_from_slice(&sz.to_le_bytes());
                out.extend_from_slice(&br_off.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&(tgts.len() as u32).to_le_bytes());
                for &t in tgts {
                    out.extend_from_slice(&t.to_le_bytes());
                }
            }
            out
        };

        // 1) Item 27b: two distinct entry sections with identical words and identically weighted
        // `.nv.info` jump-target sets emitted in different order must authenticate cleanly.
        let mut text = vec![0u8; 0x100];
        let words: Vec<u128> = (0..16).map(|i| 0x1234_0000_u128 + i).collect();
        for (i, w) in words.iter().enumerate() {
            text[i * 16..(i + 1) * 16].copy_from_slice(&w.to_le_bytes());
        }
        let shstrtab = b"\0.shstrtab\0.text.a\0.text.b\0.nv.info.a\0.nv.info.b\0";
        let info_a = encode_nv_info_entries(&[(0x20, &[0x40, 0x80]), (0x60, &[0xa0])]);
        let info_b = encode_nv_info_entries(&[(0x60, &[0xa0]), (0x20, &[0x80, 0x40])]);
        let eh_sz = 64usize;
        let off_str = eh_sz;
        let off_ta = off_str + shstrtab.len();
        let off_tb = off_ta + text.len();
        let off_ia = off_tb + text.len();
        let off_ib = off_ia + info_a.len();
        let sh_off = off_ib + info_b.len();
        let mut elf = vec![0u8; sh_off + 6 * 64];
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 2;
        elf[5] = 1;
        elf[16..18].copy_from_slice(&2u16.to_le_bytes());
        elf[18..20].copy_from_slice(&190u16.to_le_bytes());
        elf[40..48].copy_from_slice(&(sh_off as u64).to_le_bytes());
        elf[58..60].copy_from_slice(&64u16.to_le_bytes());
        elf[60..62].copy_from_slice(&6u16.to_le_bytes());
        elf[62..64].copy_from_slice(&1u16.to_le_bytes());
        elf[off_str..off_str + shstrtab.len()].copy_from_slice(shstrtab);
        elf[off_ta..off_ta + text.len()].copy_from_slice(&text);
        elf[off_tb..off_tb + text.len()].copy_from_slice(&text);
        elf[off_ia..off_ia + info_a.len()].copy_from_slice(&info_a);
        elf[off_ib..off_ib + info_b.len()].copy_from_slice(&info_b);
        let find_nm = |s: &[u8]| shstrtab.windows(s.len()).position(|w| w == s).unwrap() as u32;
        let put_sh = |buf: &mut [u8], idx: usize, nm: u32, ty: u32, off: usize, sz: usize, info: u32| {
            let p = sh_off + idx * 64;
            buf[p..p + 4].copy_from_slice(&nm.to_le_bytes());
            buf[p + 4..p + 8].copy_from_slice(&ty.to_le_bytes());
            buf[p + 24..p + 32].copy_from_slice(&(off as u64).to_le_bytes());
            buf[p + 32..p + 40].copy_from_slice(&(sz as u64).to_le_bytes());
            buf[p + 44..p + 48].copy_from_slice(&info.to_le_bytes());
        };
        put_sh(&mut elf, 1, find_nm(b".shstrtab\0"), 3, off_str, shstrtab.len(), 0);
        put_sh(&mut elf, 2, find_nm(b".text.a\0"), 1, off_ta, text.len(), 0);
        put_sh(&mut elf, 3, find_nm(b".text.b\0"), 1, off_tb, text.len(), 0);
        put_sh(&mut elf, 4, find_nm(b".nv.info.a\0"), 1, off_ia, info_a.len(), 2);
        put_sh(&mut elf, 5, find_nm(b".nv.info.b\0"), 1, off_ib, info_b.len(), 3);
        let auth = parse_and_authenticate_cubin_masked(&elf, &words, None)
            .expect("reordered identical jump targets must authenticate");
        assert_eq!(auth.jump_targets.len(), 2);

        // sh_info == 0 unlinked .nv.info yields empty targets; mis-linked sh_info=3 binds to .text.b
        // and refuses mismatch; duplicate sh_info refuses; SHT_NOBITS / corrupt .nv.info on one twin refuses.
        let mut elf_unlinked = elf.clone();
        put_sh(&mut elf_unlinked, 4, find_nm(b".nv.info.a\0"), 1, off_ia, info_a.len(), 0);
        put_sh(&mut elf_unlinked, 5, find_nm(b".nv.info.b\0"), 1, off_ib, info_b.len(), 0);
        let unlinked = parse_and_authenticate_cubin_masked(&elf_unlinked, &words, None)
            .expect("both empty sh_info=0 bind nothing identically");
        assert!(unlinked.jump_targets.is_empty());

        let mut elf_mislinked = elf.clone();
        put_sh(&mut elf_mislinked, 4, find_nm(b".nv.info.a\0"), 1, off_ia, info_a.len(), 3);
        put_sh(&mut elf_mislinked, 5, find_nm(b".nv.info.b\0"), 1, off_ib, 0, 0);
        assert!(matches!(
            parse_and_authenticate_cubin_masked(&elf_mislinked, &words, None),
            Err(ElfError::AmbiguousTextSection { .. })
        ));

        let mut elf_dup_info = elf.clone();
        put_sh(&mut elf_dup_info, 5, find_nm(b".nv.info.b\0"), 1, off_ib, info_b.len(), 2);
        assert!(matches!(
            parse_and_authenticate_cubin_masked(&elf_dup_info, &words, None),
            Err(ElfError::AmbiguousTextSection { .. })
        ));

        let mut elf_nobits = elf.clone();
        put_sh(&mut elf_nobits, 4, find_nm(b".nv.info.a\0"), 1, off_ia, 0, 2);
        put_sh(&mut elf_nobits, 5, find_nm(b".nv.info.b\0"), 8, off_ib, info_b.len(), 3);
        assert!(matches!(
            parse_and_authenticate_cubin_masked(&elf_nobits, &words, None),
            Err(ElfError::AmbiguousTextSection { .. })
        ));

        // 2) Item 9: two identical `.text` sections whose `STO_CUDA_ENTRY` symbols resolve to the SAME entry
        // name must be refused as `AmbiguousTextSection`.
        let word1 = [0x1234_u128];
        let word1_bytes = word1[0].to_le_bytes();
        let sh2 = b"\0.shstrtab\0.strtab\0.symtab\0.text.first\0.text.second\0";
        let strtab = b"\0same_entry\0";
        let sym_name_off = 1u32;
        let mut symtab = vec![0u8; 3 * 24];
        for (sym_i, sec_idx) in [(1usize, 4u16), (2usize, 5u16)] {
            let p = sym_i * 24;
            symtab[p..p + 4].copy_from_slice(&sym_name_off.to_le_bytes());
            symtab[p + 4] = 0x12; // STB_GLOBAL | STT_FUNC
            symtab[p + 5] = 0x10; // STO_CUDA_ENTRY
            symtab[p + 6..p + 8].copy_from_slice(&sec_idx.to_le_bytes());
        }
        let off_sh2 = 64usize;
        let off_st = off_sh2 + sh2.len();
        let off_sym = off_st + strtab.len();
        let off_tx1 = off_sym + symtab.len();
        let off_tx2 = off_tx1 + 16;
        let sh2_off = off_tx2 + 16;
        let mut elf2 = vec![0u8; sh2_off + 6 * 64];
        elf2[0..4].copy_from_slice(b"\x7fELF");
        elf2[4] = 2;
        elf2[5] = 1;
        elf2[16..18].copy_from_slice(&2u16.to_le_bytes());
        elf2[18..20].copy_from_slice(&190u16.to_le_bytes());
        elf2[40..48].copy_from_slice(&(sh2_off as u64).to_le_bytes());
        elf2[58..60].copy_from_slice(&64u16.to_le_bytes());
        elf2[60..62].copy_from_slice(&6u16.to_le_bytes());
        elf2[62..64].copy_from_slice(&1u16.to_le_bytes());
        elf2[off_sh2..off_sh2 + sh2.len()].copy_from_slice(sh2);
        elf2[off_st..off_st + strtab.len()].copy_from_slice(strtab);
        elf2[off_sym..off_sym + symtab.len()].copy_from_slice(&symtab);
        elf2[off_tx1..off_tx1 + 16].copy_from_slice(&word1_bytes);
        elf2[off_tx2..off_tx2 + 16].copy_from_slice(&word1_bytes);
        let find2 = |s: &[u8]| sh2.windows(s.len()).position(|w| w == s).unwrap() as u32;
        let put2 = |buf: &mut [u8], idx: usize, nm: u32, ty: u32, off: usize, sz: usize, link: u32, entsize: u64| {
            let p = sh2_off + idx * 64;
            buf[p..p + 4].copy_from_slice(&nm.to_le_bytes());
            buf[p + 4..p + 8].copy_from_slice(&ty.to_le_bytes());
            buf[p + 24..p + 32].copy_from_slice(&(off as u64).to_le_bytes());
            buf[p + 32..p + 40].copy_from_slice(&(sz as u64).to_le_bytes());
            buf[p + 40..p + 44].copy_from_slice(&link.to_le_bytes());
            buf[p + 56..p + 64].copy_from_slice(&entsize.to_le_bytes());
        };
        put2(&mut elf2, 1, find2(b".shstrtab\0"), 3, off_sh2, sh2.len(), 0, 0);
        put2(&mut elf2, 2, find2(b".strtab\0"), 3, off_st, strtab.len(), 0, 0);
        put2(&mut elf2, 3, find2(b".symtab\0"), 2, off_sym, symtab.len(), 2, 24);
        put2(&mut elf2, 4, find2(b".text.first\0"), 1, off_tx1, 16, 0, 0);
        put2(&mut elf2, 5, find2(b".text.second\0"), 1, off_tx2, 16, 0, 0);
        let dup_err = parse_and_authenticate_cubin_masked(&elf2, &word1, None)
            .expect_err("duplicate resolved STO_CUDA_ENTRY name must refuse");
        assert!(matches!(dup_err, ElfError::AmbiguousTextSection { .. }), "got {dup_err:?}");
    }
}
