// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! Append an 8-byte, 8-aligned pointer parameter, matching nvcc byte-diff fixtures (tests/param_append.rs).
//! KPARAM_INFO records descend by ordinal; insert the highest ordinal at the head of the run.
//! PARAM_CBANK word 1 is base | total_size<<16; read base, never assume it (0x380 sm_100+, 0x210 sm_90, 0x160 older).
//! Update CBANK_PARAM_SIZE/HVAL and constant0 length=base+total; leave global resource metadata unchanged.
//! Mercury parameter runs are mirrored only when they match, despite lacking PARAM_CBANK.
//! KPARAM_INFO bytes: index u32 at 0 (always zero), ordinal u16 at 4, offset u16 at 6, packed u32 at 8.
//! Packed bits: [0,8) pointee logAlignment; [8,12) address space (5 sm_100+ pointer, 0 older/nonpointer, 4 PTX global pointer);
//! [12,17) cbank id=0x1f (bit16 set); bit17 means non-cbank; [18,32) size in bytes.
//! KPARAM_INFO_V2 (nvcc 13.4: a parameter block past 0x1100 bytes) has the same bytes but packs size
//! [0,16), logAlignment [16,24) and space [24,28), with no cbank field (cuobjdump's decode); a kernel's
//! run is all one kind, so an append that takes a KPARAM_INFO block past 0x1100 refuses.
//! SASS reads c[0x0][base+offset]. Unknown layouts refuse before publication.

use crate::cubin::Cubin;
use crate::nvinfo::{self, attr, EiFmt, Entry};

/// Size in bytes of the appended pointer parameter.
pub const PTR_SIZE: u16 = 8;
/// Alignment in bytes of the appended pointer parameter.
pub const PTR_ALIGN: u16 = 8;

/// CUDA 13.4 uses pointer address space 5 on sm_100+ and 0 earlier.
const POINTER_SPACE_FROM_SM: u32 = 100;
/// PTX .param .u64 .ptr .global uses address space 4 (Triton 3.7.1/ptxas sm_120a).
/// Existing known spaces remain verbatim; appended records use POINTER_SPACE.
const POINTER_SPACE: u8 = 5;
/// PTX .param .u64 .ptr .global uses address space 4 (Triton 3.7.1/ptxas sm_120a).
/// Existing known spaces remain verbatim; appended records use POINTER_SPACE.
const GLOBAL_POINTER_SPACE: u8 = 4;
/// The longest parameter block nvcc 13.4 describes with KPARAM_INFO; a longer one is all _V2.
const V1_MAX_BLOCK: u32 = 0x1100;

/// Why an append refused. Every variant names the exact thing that was wrong;
/// nothing is written when one is returned.
#[derive(Debug)]
pub enum Error {
    /// The cubin has no `.text.<kernel>` for this name.
    NoSuchKernel(String),
    /// The kernel has no `.nv.info.<kernel>` section, so it carries no
    /// parameter metadata to extend.
    NoInfoSection { kernel: String },
    /// Inexact streams refuse; lenient parsing would silently discard their tails.
    CorruptNvInfo { section: String, reason: String },
    /// Without PARAM_CBANK the architecture-specific parameter-block base is unknown; refuse.
    NoParamCbank { kernel: String },
    /// The parameter metadata does not match the layout this edit understands.
    UnsupportedParamLayout { kernel: String, reason: String },
    /// The appended parameter would push the parameter block past what the
    /// 16-bit size fields can express.
    ParamSpaceOverflow { kernel: String, needed: u32 },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::NoSuchKernel(k) => write!(f, "param-append: no such kernel: {k}"),
            Error::NoInfoSection { kernel } => write!(
                f,
                "param-append: kernel {kernel} has no .nv.info.{kernel} section, so it has no parameter metadata"
            ),
            Error::CorruptNvInfo { section, reason } => {
                write!(f, "param-append: section {section} is corrupt: {reason}")
            }
            Error::NoParamCbank { kernel } => write!(
                f,
                "param-append: kernel {kernel} has parameter records but no EIATTR_PARAM_CBANK, so the parameter block's offset in constant bank 0 is unknown"
            ),
            Error::UnsupportedParamLayout { kernel, reason } => write!(
                f,
                "param-append: kernel {kernel} has an unsupported parameter layout: {reason}"
            ),
            Error::ParamSpaceOverflow { kernel, needed } => write!(
                f,
                "param-append: kernel {kernel} would need {needed:#x} parameter bytes, past the 16-bit limit {:#x}",
                u16::MAX
            ),
        }
    }
}

impl std::error::Error for Error {}

impl From<Error> for std::io::Error {
    fn from(e: Error) -> std::io::Error {
        std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string())
    }
}

type Result<T> = std::result::Result<T, Error>;

/// What [`append_pointer_param`] added.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppendedParam {
    pub kernel: String,
    /// The new parameter's ordinal — it is now the kernel's last parameter.
    pub ordinal: u16,
    /// Byte offset inside the parameter block.
    pub param_offset: u16,
    /// Byte offset in constant bank 0: the SASS reads `c[0x0][cbank_offset]`.
    pub cbank_offset: u32,
    /// Size in bytes (always [`PTR_SIZE`]).
    pub size: u16,
    /// Total parameter bytes after the append — the count the driver validates
    /// a launch's parameter buffer against.
    pub cbank_param_size: u16,
    /// Whether the Mercury copy of the metadata was updated too.
    pub mercury_updated: bool,
}

impl AppendedParam {
    /// The machine-readable `param-append@1` line the CLI prints.
    pub fn to_json(&self) -> String {
        format!(
            "param-append@1 {{\"kernel\": {}, \"offset\": \"{:#x}\", \"size\": {}, \"ordinal\": {}}}",
            crate::json::json_string(&self.kernel),
            self.cbank_offset,
            self.size,
            self.ordinal
        )
    }
}

/// Append the pointer and update count/bank metadata atomically; returned layout is ready to serialize.
pub fn append_pointer_param(cb: &mut Cubin, kernel: &str) -> Result<AppendedParam> {
    crate::suspended::require_editable(cb.target_sm()).map_err(|reason| Error::UnsupportedParamLayout {
        kernel: kernel.to_string(),
        reason,
    })?;
    cb.transaction(|work| append_in_place(work, kernel))
}

fn append_in_place(cb: &mut Cubin, kernel: &str) -> Result<AppendedParam> {
    let k = cb
        .kernel(kernel)
        .ok_or_else(|| Error::NoSuchKernel(kernel.to_string()))?;
    let isec = k.info_section.ok_or_else(|| Error::NoInfoSection {
        kernel: kernel.to_string(),
    })?;

    let iname = cb.elf.section_name(isec);
    let mut entries = parse_checked(&cb.elf.sections[isec].data, &iname)?;
    let layout = ParamLayout::read(kernel, &entries)?;

    // Use u32 intermediates so the 16-bit parameter ceiling refuses instead of wrapping.
    let param_offset = align_up(layout.total as u32, PTR_ALIGN as u32);
    let new_total = param_offset + PTR_SIZE as u32;
    if new_total > u16::MAX as u32 || layout.base as u32 + new_total > u16::MAX as u32 {
        return Err(Error::ParamSpaceOverflow {
            kernel: kernel.to_string(),
            needed: new_total,
        });
    }
    if layout.attr == attr::KPARAM_INFO && new_total > V1_MAX_BLOCK {
        return Err(Error::UnsupportedParamLayout {
            kernel: kernel.to_string(),
            reason: format!(
                "the pointer would take its KPARAM_INFO block to {new_total:#x} bytes, past the \
                 {V1_MAX_BLOCK:#x} nvcc describes with KPARAM_INFO (a longer block is all \
                 KPARAM_INFO_V2 records)"
            ),
        });
    }
    // A pointer's address space. Before the reported case the SM of a cubin of ELF ABI version 1 to 7 read as
    // a small number, so it got space 0, as it still does below sm_100; whether a CUDA 12 cubin
    // for sm_100 or later wants space 5 has not been checked, so that one case refuses.
    let sm = cb.sm_arch();
    let space = if sm < POINTER_SPACE_FROM_SM {
        0
    } else if let Some(abiver) = cb.elf.header.legacy_abi_version() {
        return Err(Error::UnsupportedParamLayout {
            kernel: kernel.to_string(),
            reason: format!(
                "the cubin's ELF ABI version is {abiver}, which CUDA 12 writes, and the address \
                 space of a pointer parameter in such a cubin for sm_{POINTER_SPACE_FROM_SM} or \
                 later (this one is sm_{sm}) has not been checked (#6444)"
            ),
        });
    } else {
        POINTER_SPACE
    };
    let param_offset = param_offset as u16;
    let new_total = new_total as u16;
    let ordinal = layout.count as u16;

    // The new record: the kernel's own conventions, a pointer's address space,
    // and this parameter's ordinal / offset / size.
    let record = encode_kparam_info(
        KParamFields {
            index: 0,
            ordinal,
            offset: param_offset,
            log_alignment: 0,
            space,
            cbank: layout.cbank,
            size: PTR_SIZE,
        },
        layout.attr,
    );

    // 1. The parameter record, at the head of the descending-ordinal run.
    entries.insert(
        layout.kparam_at,
        Entry {
            fmt: EiFmt::Sval,
            attr: layout.attr,
            payload: record.clone(),
        },
    );
    // Every index at or after the insertion point moved by one.
    let bump = |i: usize| if i >= layout.kparam_at { i + 1 } else { i };

    // 2. EIATTR_PARAM_CBANK word 1 = base | total << 16.
    let cbank_at = bump(layout.cbank_at);
    entries[cbank_at].payload[4..8]
        .copy_from_slice(&(layout.base as u32 | (new_total as u32) << 16).to_le_bytes());

    // 3. EIATTR_CBANK_PARAM_SIZE, the same total.
    let size_at = bump(layout.size_at);
    entries[size_at].payload = new_total.to_le_bytes().to_vec();

    cb.try_set_nvinfo_entries(isec, &entries)
        .map_err(|e| Error::CorruptNvInfo {
            section: format!(".nv.info.{kernel}"),
            reason: e.to_string(),
        })?;

    // 4. The parameter bank itself is `base + total` bytes long.
    let c0 = k.const0_section.ok_or_else(|| Error::UnsupportedParamLayout {
        kernel: kernel.to_string(),
        reason: format!(
            "EIATTR_PARAM_CBANK names a parameter block at {:#x} but there is no .nv.constant0.{kernel} section to hold it",
            layout.base
        ),
    })?;
    let have = cb.elf.sections[c0].data.len() as u32;
    let want_before = layout.base as u32 + layout.total as u32;
    if have != want_before {
        return Err(Error::UnsupportedParamLayout {
            kernel: kernel.to_string(),
            reason: format!(
                ".nv.constant0.{kernel} is {have:#x} bytes; the parameter metadata says it should be {want_before:#x} (base {:#x} + size {:#x})",
                layout.base, layout.total
            ),
        });
    }
    let mut bank = cb.elf.sections[c0].data.clone();
    bank.resize((layout.base as u32 + new_total as u32) as usize, 0);
    cb.set_section_data(c0, bank);

    // 5. The Blackwell "Mercury" copy of the same metadata, when it matches.
    let mercury_updated = mirror_mercury(cb, kernel, &layout, &record)?;

    cb.relayout();

    Ok(AppendedParam {
        kernel: kernel.to_string(),
        ordinal,
        param_offset,
        cbank_offset: layout.base as u32 + param_offset as u32,
        size: PTR_SIZE,
        cbank_param_size: new_total,
        mercury_updated,
    })
}

/// Mirror only matching Mercury parameter runs; unmatched forward-compatibility encodings remain untouched.
fn mirror_mercury(
    cb: &mut Cubin,
    kernel: &str,
    layout: &ParamLayout,
    record: &[u8],
) -> Result<bool> {
    let name = format!(".nv.merc.nv.info.{kernel}");
    let Some(msec) = cb.elf.find_section(&name) else {
        return Ok(false);
    };
    let entries = parse_checked(&cb.elf.sections[msec].data, &name)?;
    let Some(at) = entries.iter().position(|e| e.attr == layout.attr) else {
        return Ok(false);
    };
    let run: Vec<&Entry> = entries
        .iter()
        .skip(at)
        .take_while(|e| e.attr == layout.attr)
        .collect();
    // Only mirror when the Mercury run is the same parameter list, record for
    // record. Anything else is a stale or different encoding.
    if run.len() != layout.count {
        return Ok(false);
    }
    for (mine, theirs) in layout.records.iter().zip(&run) {
        if theirs.payload != *mine {
            return Ok(false);
        }
    }
    let mut entries = entries;
    entries.insert(
        at,
        Entry {
            fmt: EiFmt::Sval,
            attr: layout.attr,
            payload: record.to_vec(),
        },
    );
    cb.try_set_nvinfo_entries(msec, &entries)
        .map_err(|e| Error::CorruptNvInfo {
            section: name,
            reason: e.to_string(),
        })?;
    Ok(true)
}

/// Reject streams that would reserialize short rather than silently dropping their tails.
fn parse_checked(body: &[u8], section: &str) -> Result<Vec<Entry>> {
    nvinfo::parse_exact(body).map_err(|ok| Error::CorruptNvInfo {
        section: section.to_string(),
        reason: format!(
            "the attribute stream is {} bytes but only the first {ok} re-serialize (a truncated entry or an unknown format byte)",
            body.len()
        ),
    })
}

/// cbank id 0x1f occupies [12,17): bit16 is set; non-cbank bit17 remains clear.
struct KParamFields {
    index: u32,
    ordinal: u16,
    offset: u16,
    log_alignment: u8,
    space: u8,
    cbank: u8,
    size: u16,
}

fn encode_kparam_info(f: KParamFields, kind: u8) -> Vec<u8> {
    let packed = if kind == attr::KPARAM_INFO_V2 {
        f.size as u32 | (f.log_alignment as u32) << 16 | (f.space as u32) << 24
    } else {
        f.log_alignment as u32
            | (f.space as u32) << 8
            | (f.cbank as u32) << 12
            | (f.size as u32) << 18
    };
    let mut p = Vec::with_capacity(12);
    p.extend_from_slice(&f.index.to_le_bytes());
    p.extend_from_slice(&f.ordinal.to_le_bytes());
    p.extend_from_slice(&f.offset.to_le_bytes());
    p.extend_from_slice(&packed.to_le_bytes());
    p
}

/// Everything the append needs to know about a kernel's parameters, after every
/// assumption has been checked.
struct ParamLayout {
    /// The records' attribute: `EIATTR_KPARAM_INFO`, or `_V2` past 0x1100 bytes of parameters.
    attr: u8,
    /// Index of the first record — the insertion point.
    kparam_at: usize,
    /// Parameter count.
    count: usize,
    /// Index of the one `EIATTR_PARAM_CBANK` entry.
    cbank_at: usize,
    /// Index of the one `EIATTR_CBANK_PARAM_SIZE` entry.
    size_at: usize,
    /// Byte offset of the parameter block inside constant bank 0.
    base: u16,
    /// Parameter bytes in use before the append.
    total: u16,
    /// The constant bank id the existing records use.
    cbank: u8,
    /// The existing records' payloads, in stream order (descending ordinal).
    records: Vec<Vec<u8>>,
}

impl ParamLayout {
    fn read(kernel: &str, entries: &[Entry]) -> Result<ParamLayout> {
        let bad = |reason: String| Error::UnsupportedParamLayout {
            kernel: kernel.to_string(),
            reason,
        };

        // One kind of record per kernel: a mix would invent a signature ptxas never writes.
        let (v1, v2) = (
            indices_of(entries, attr::KPARAM_INFO),
            indices_of(entries, attr::KPARAM_INFO_V2),
        );
        if !v1.is_empty() && !v2.is_empty() {
            return Err(bad(
                "it mixes EIATTR_KPARAM_INFO and EIATTR_KPARAM_INFO_V2 records".to_string(),
            ));
        }
        let (kind, kparams) = if v2.is_empty() {
            (attr::KPARAM_INFO, v1)
        } else {
            (attr::KPARAM_INFO_V2, v2)
        };
        if kparams.is_empty() {
            return Err(bad(
                "it has no EIATTR_KPARAM_INFO records, so there is no parameter to append after"
                    .to_string(),
            ));
        }
        let kparam_at = kparams[0];
        if kparams != (kparam_at..kparam_at + kparams.len()).collect::<Vec<_>>() {
            return Err(bad(format!(
                "its EIATTR_KPARAM_INFO records are not one contiguous run (entries {kparams:?})"
            )));
        }

        // Decode every record and check the fields this edit copies or extends.
        let mut cbank: Option<u8> = None;
        let mut ordinals: Vec<u16> = Vec::with_capacity(kparams.len());
        let mut total = 0u32;
        let mut records = Vec::with_capacity(kparams.len());
        for &i in &kparams {
            let p = &entries[i].payload;
            let r = match (kind, p.len()) {
                (attr::KPARAM_INFO_V2, 12) => {
                    let Some(v2) = nvinfo::KParamInfoV2::parse(p) else {
                        return Err(bad("invalid KPARAM_INFO_V2 record".to_string()));
                    };
                    if v2.reserved_high != 0 {
                        let packed = u32::from_le_bytes([p[8], p[9], p[10], p[11]]);
                        return Err(bad(format!(
                            "parameter {} has unknown bits in its V2 record (packed {packed:#x})",
                            v2.ordinal
                        )));
                    }
                    // Map V2 fields onto KParamInfo; V2 implicitly targets constant bank 0 (0x1f).
                    nvinfo::KParamInfo {
                        index: v2.index,
                        ordinal: v2.ordinal,
                        offset: v2.offset,
                        log_alignment: v2.log_alignment,
                        space: v2.space,
                        cbank: 0x1f,
                        is_cbank: true,
                        size_bytes: v2.size_bytes,
                    }
                }
                (attr::KPARAM_INFO, 12) => nvinfo::KParamInfo::parse(p)
                    .ok_or_else(|| bad("invalid KPARAM_INFO record".to_string()))?,
                _ => {
                    return Err(bad(format!(
                        "an EIATTR_KPARAM_INFO record is {} bytes; every known record is 12",
                        p.len()
                    )))
                }
            };
            let ordinal = r.ordinal;
            if r.index != 0 {
                return Err(bad(format!(
                    "parameter {ordinal} has index {:#x}; every known record has index 0",
                    r.index
                )));
            }
            if !r.is_cbank {
                return Err(bad(format!(
                    "parameter {ordinal} is not in a constant bank (packed {:#x})",
                    u32::from_le_bytes([p[8], p[9], p[10], p[11]])
                )));
            }
            if r.space != 0 && r.space != POINTER_SPACE && r.space != GLOBAL_POINTER_SPACE {
                return Err(bad(format!(
                    "parameter {ordinal} has address space {:#x}; only 0, \
                     {GLOBAL_POINTER_SPACE:#x} and {POINTER_SPACE:#x} are known",
                    r.space
                )));
            }
            let c = *cbank.get_or_insert(r.cbank);
            if c != r.cbank {
                return Err(bad(format!(
                    "its parameters disagree on the constant bank id ({c:#x} and {:#x})",
                    r.cbank
                )));
            }
            ordinals.push(ordinal);
            total = total.max(r.offset as u32 + r.size_bytes as u32);
            records.push(p.clone());
        }

        // The records run highest ordinal first, and cover 0..count-1 exactly.
        let mut sorted = ordinals.clone();
        sorted.sort_unstable();
        sorted.dedup();
        if sorted.len() != ordinals.len()
            || sorted.first() != Some(&0)
            || sorted.last() != Some(&((ordinals.len() - 1) as u16))
        {
            return Err(bad(format!(
                "its parameter ordinals are {ordinals:?}, not 0..{}",
                ordinals.len() - 1
            )));
        }
        if !ordinals.windows(2).all(|w| w[0] > w[1]) {
            return Err(bad(format!(
                "its EIATTR_KPARAM_INFO records are not in descending ordinal order ({ordinals:?})"
            )));
        }

        // EIATTR_PARAM_CBANK: exactly one, 8 bytes, `sym` then `base | size<<16`.
        let cbanks = indices_of(entries, attr::PARAM_CBANK);
        if cbanks.is_empty() {
            return Err(Error::NoParamCbank {
                kernel: kernel.to_string(),
            });
        }
        if cbanks.len() != 1 {
            return Err(bad(format!(
                "it has {} EIATTR_PARAM_CBANK entries; exactly one is expected",
                cbanks.len()
            )));
        }
        let cbank_at = cbanks[0];
        if entries[cbank_at].payload.len() != 8 {
            return Err(bad(format!(
                "its EIATTR_PARAM_CBANK payload is {} bytes; 8 are expected",
                entries[cbank_at].payload.len()
            )));
        }
        let w1 = u32::from_le_bytes([
            entries[cbank_at].payload[4],
            entries[cbank_at].payload[5],
            entries[cbank_at].payload[6],
            entries[cbank_at].payload[7],
        ]);
        let base = (w1 & 0xffff) as u16;
        let declared = (w1 >> 16) as u16;
        if declared as u32 != total {
            return Err(bad(format!(
                "EIATTR_PARAM_CBANK says the parameter block is {declared:#x} bytes but its records end at {total:#x}"
            )));
        }

        // EIATTR_CBANK_PARAM_SIZE: exactly one, and it must agree.
        let sizes = indices_of(entries, attr::CBANK_PARAM_SIZE);
        if sizes.len() != 1 {
            return Err(bad(format!(
                "it has {} EIATTR_CBANK_PARAM_SIZE entries; exactly one is expected",
                sizes.len()
            )));
        }
        let size_at = sizes[0];
        if entries[size_at].fmt != EiFmt::Hval {
            return Err(bad(format!(
                "its EIATTR_CBANK_PARAM_SIZE is {}, not the expected EIFMT_HVAL",
                entries[size_at].fmt.name()
            )));
        }
        if entries[size_at].h_value() != declared {
            return Err(bad(format!(
                "EIATTR_CBANK_PARAM_SIZE is {:#x} but EIATTR_PARAM_CBANK says {declared:#x}",
                entries[size_at].h_value()
            )));
        }

        Ok(ParamLayout {
            attr: kind,
            kparam_at,
            count: kparams.len(),
            cbank_at,
            size_at,
            base,
            total: declared,
            cbank: cbank.expect("the KPARAM run is not empty"),
            records,
        })
    }
}

/// The stream positions of every `attr` entry.
fn indices_of(entries: &[Entry], attr: u8) -> Vec<usize> {
    entries
        .iter()
        .enumerate()
        .filter(|(_, e)| e.attr == attr)
        .map(|(i, _)| i)
        .collect()
}

#[inline]
fn align_up(v: u32, align: u32) -> u32 {
    debug_assert!(align.is_power_of_two());
    (v + (align - 1)) & !(align - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_escapes_the_kernel_name() {
        let a = AppendedParam {
            kernel: "a\"b\\c".to_string(),
            ordinal: 2,
            param_offset: 8,
            cbank_offset: 0x388,
            size: 8,
            cbank_param_size: 0x18,
            mercury_updated: true,
        };
        assert_eq!(
            a.to_json(),
            "param-append@1 {\"kernel\": \"a\\\"b\\\\c\", \"offset\": \"0x388\", \"size\": 8, \"ordinal\": 2}"
        );
    }

    /// The packed word is rebuilt from fields; a round trip through the
    /// crate's own decoder must give back what we put in.
    #[test]
    fn packed_word_matches_the_ground_truth_record() {
        // The sm_100a `unsigned long *ktime0` record nvcc emits for ordinal 2.
        let want: [u8; 12] = [
            0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x10, 0x00, 0x00, 0xf5, 0x21, 0x00,
        ];
        let got = encode_kparam_info(
            KParamFields {
                index: 0,
                ordinal: 2,
                offset: 0x10,
                log_alignment: 0,
                space: POINTER_SPACE,
                cbank: 0x1f,
                size: PTR_SIZE,
            },
            attr::KPARAM_INFO,
        );
        assert_eq!(got, want);
        let p = nvinfo::KParamInfo::parse(&got).unwrap();
        assert_eq!(
            (p.index, p.ordinal, p.offset, p.size_bytes),
            (0, 2, 0x10, 8)
        );
        assert!(p.is_cbank);
        assert_eq!((p.space, p.cbank, p.log_alignment), (5, 0x1f, 0));
    }

    #[test]
    fn align_up_rounds_to_the_next_multiple() {
        assert_eq!(align_up(0, 8), 0);
        assert_eq!(align_up(1, 8), 8);
        assert_eq!(align_up(0xd, 8), 0x10);
        assert_eq!(align_up(0x10, 8), 0x10);
        // A block at the 16-bit ceiling must round up, not wrap.
        assert_eq!(align_up(u16::MAX as u32, 8), 0x1_0000);
    }
}
