// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! Give a kernel compile-time cluster dims after the fact (`cuda-edit
//! cluster-dims`).
//!
//! A kernel whose cluster is a runtime launch attribute (CuTe DSL, a plain
//! CUDA kernel launched with `cudaLaunchAttributeClusterDimension`) carries no
//! cluster in its cubin. A launcher that clusters only from the function's
//! `REQUIRED_CLUSTER_*` attributes (the KernelBox worker) then launches it
//! without one. Appending the two records `nvcc` writes for
//! `__cluster_dims__(x, y, z)` fixes that:
//!
//! * `EIATTR_EXPLICIT_CLUSTER` (0x3e), `EIFMT_NVAL`, value 0;
//! * `EIATTR_CTA_PER_CLUSTER` (0x3d), `EIFMT_SVAL`, 12 bytes: `x y z` as u32.
//!
//! They go at the end of `.nv.info.<kernel>` and, when the cubin has one, of
//! its Mercury copy `.nv.merc.nv.info.<kernel>`, which `nvcc` also fills for
//! `__cluster_dims__`. Each grown section's data moves to the end of the file
//! and only its `sh_offset`/`sh_size` change: no other byte of the file moves,
//! the SASS is untouched, and the vacated bytes stay where they were. This is
//! the byte-exact behaviour of the design's oracle
//! (`cudaparsers/tests/fixtures/inject_cluster.py`, run once per
//! section) for sections aligned to at most 4 bytes, which every NVIDIA
//! `.nv.info` is (a stricter `sh_addralign` is honoured, where the oracle
//! would not), and it works on raw bytes rather than through
//! [`crate::cubin::Cubin::relayout`] for that reason.
//!
//! Refusals, each named by a stable code at the head of its message:
//!
//! * `cluster_conflict`: the kernel already requires a different cluster, or
//!   an explicit cluster with no dims, or a `MAX_CLUSTER_RANK` below `x*y*z`;
//! * `bad_cluster`: a zero dim, more than 16 CTAs, an arch below sm_90, or a
//!   cubin of ELF ABI version 1 to 7, which CUDA 12 and older write (before
//!   the reported case its SM read as a small number, so it refused as an arch below sm_90);
//! * `no_such_kernel`, `not_an_entry`, `no_info_section`, `corrupt_nv_info`,
//!   `unsupported_layout` (a segment mapping a byte the edit touches, a
//!   duplicate name, or a cluster record in a global `.nv.info`).
//!
//! The same dims already declared is not an error: the result says
//! `unchanged` and the bytes are the input's.

use crate::cubin::Cubin;
use crate::elf::{self, Elf, SectionHeader};
use crate::nvinfo::{self, attr, EiFmt};
use std::fmt;

/// The most CTAs a cluster may hold on any CUDA GPU (the non-portable limit
/// of sm_90 and sm_100; the portable one is 8).
pub const MAX_CLUSTER_CTAS: u32 = 16;

/// The first architecture with thread-block clusters.
pub const MIN_CLUSTER_SM: u32 = 90;

/// A refusal: a stable `code` plus a human message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub code: &'static str,
    pub message: String,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for Error {}

impl From<Error> for std::io::Error {
    fn from(e: Error) -> std::io::Error {
        std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string())
    }
}

fn err(code: &'static str, message: impl Into<String>) -> Error {
    Error {
        code,
        message: message.into(),
    }
}

/// What [`set_cluster_dims`] did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClusterEdit {
    pub kernel: String,
    pub cluster: [u32; 3],
    /// The dims the kernel's `.nv.info` declared before, if any.
    pub was: Option<[u32; 3]>,
    /// The sections that grew, in the order they were appended.
    pub sections: Vec<String>,
    /// The output bytes (the input's when nothing needed appending).
    pub bytes: Vec<u8>,
}

impl ClusterEdit {
    /// True when the kernel already declared these dims everywhere.
    pub fn unchanged(&self) -> bool {
        self.sections.is_empty()
    }

    /// The `cluster-dims@1` stdout line (without the bytes).
    pub fn to_json(&self) -> String {
        let dims = |d: &[u32; 3]| format!("[{}, {}, {}]", d[0], d[1], d[2]);
        let sections: Vec<String> = self
            .sections
            .iter()
            .map(|s| crate::json::json_string(s))
            .collect();
        format!(
            "cluster-dims@1 {{\"kernel\": {}, \"cluster\": {}, \"was\": {}, \"unchanged\": {}, \"sections\": [{}]}}",
            crate::json::json_string(&self.kernel),
            dims(&self.cluster),
            self.was.as_ref().map(dims).unwrap_or_else(|| "null".into()),
            self.unchanged(),
            sections.join(", ")
        )
    }
}

/// The two records, exactly as `nvcc` writes them for `__cluster_dims__`.
pub fn cluster_records(dims: [u32; 3]) -> Vec<u8> {
    let mut out = vec![EiFmt::Nval as u8, attr::EXPLICIT_CLUSTER, 0, 0];
    out.extend_from_slice(&[EiFmt::Sval as u8, attr::CTA_PER_CLUSTER, 12, 0]);
    for d in dims {
        out.extend_from_slice(&d.to_le_bytes());
    }
    out
}

/// A section's cluster state.
enum State {
    /// No cluster record: append both.
    None,
    /// Already declares these dims: leave it.
    Same,
}

/// Read one attribute stream's cluster records and decide against `dims`.
fn section_state(
    name: &str,
    body: &[u8],
    kernel: &str,
    dims: [u32; 3],
    was: &mut Option<[u32; 3]>,
) -> Result<State, Error> {
    let entries = nvinfo::parse_exact(body).map_err(|n| {
        err(
            "corrupt_nv_info",
            format!(
                "{name} re-serializes to only {n} of its {} bytes",
                body.len()
            ),
        )
    })?;
    let mut explicit = false;
    let mut cta: Option<[u32; 3]> = None;
    for e in &entries {
        match e.attr {
            attr::EXPLICIT_CLUSTER => explicit = true,
            attr::CTA_PER_CLUSTER => {
                let v = e.u32_list();
                if e.fmt != EiFmt::Sval || e.payload.len() != 12 {
                    return Err(err(
                        "corrupt_nv_info",
                        format!("{name}: EIATTR_CTA_PER_CLUSTER is not a 12-byte SVAL"),
                    ));
                }
                let d = [v[0], v[1], v[2]];
                if cta.is_some_and(|c| c != d) {
                    return Err(err(
                        "cluster_conflict",
                        format!("{name} declares two different clusters"),
                    ));
                }
                cta = Some(d);
            }
            attr::MAX_CLUSTER_RANK => {
                // nvcc writes a 4-byte SVAL; any other encoding is one this
                // edit cannot read a cap from, so it refuses.
                if e.fmt != EiFmt::Sval || e.payload.len() != 4 {
                    return Err(err(
                        "corrupt_nv_info",
                        format!("{name}: EIATTR_MAX_CLUSTER_RANK is not a 4-byte SVAL"),
                    ));
                }
                let rank = e.u32_list()[0];
                let n = dims[0] * dims[1] * dims[2];
                if n > rank {
                    return Err(err(
                        "cluster_conflict",
                        format!(
                            "kernel {kernel}: {name} caps the cluster at {rank} CTAs (EIATTR_MAX_CLUSTER_RANK); {:?} has {n}",
                            dims
                        ),
                    ));
                }
            }
            _ => {}
        }
    }
    match cta {
        Some(d) => {
            was.get_or_insert(d);
            if d == dims {
                Ok(State::Same)
            } else {
                Err(err(
                    "cluster_conflict",
                    format!(
                        "kernel {kernel} already requires cluster {d:?} ({name}), not {dims:?}"
                    ),
                ))
            }
        }
        None if explicit => Err(err(
            "cluster_conflict",
            format!(
                "kernel {kernel}: {name} requires an explicit cluster with no compile-time dims \
(EIATTR_EXPLICIT_CLUSTER without EIATTR_CTA_PER_CLUSTER)"
            ),
        )),
        None => Ok(State::None),
    }
}

fn align_up(v: usize, a: usize) -> usize {
    v.div_ceil(a) * a
}

/// Give `kernel` the compile-time cluster `dims`. `data` is a raw cubin; the
/// result carries the new bytes. See the module docs for what changes.
pub fn set_cluster_dims(data: &[u8], kernel: &str, dims: [u32; 3]) -> Result<ClusterEdit, Error> {
    if dims.contains(&0) {
        return Err(err(
            "bad_cluster",
            format!("cluster dims must be >= 1, not {dims:?}"),
        ));
    }
    let n = dims.iter().try_fold(1u32, |a, &d| a.checked_mul(d));
    if n.is_none_or(|n| n > MAX_CLUSTER_CTAS) {
        return Err(err(
            "bad_cluster",
            format!(
                "cluster {dims:?} holds more than {MAX_CLUSTER_CTAS} CTAs, the hardware maximum"
            ),
        ));
    }
    let cb = Cubin::parse(data).map_err(|e| err("unsupported_layout", e.to_string()))?;
    crate::suspended::require_editable(cb.target_sm()).map_err(|why| err("bad_cluster", why))?;
    // `bad_cluster`, the code this refusal had before the reported case, is the one KernelScope passes on to
    // the person; `unsupported_layout` reaches them as an internal failure.
    if let Some(why) = cb.elf.header.legacy_abi_refusal() {
        return Err(err("bad_cluster", why));
    }
    let sm = cb.sm_arch();
    if sm < MIN_CLUSTER_SM {
        return Err(err(
            "bad_cluster",
            format!("sm_{sm} has no thread-block clusters (sm_{MIN_CLUSTER_SM} or newer)"),
        ));
    }
    let k = cb
        .kernel(kernel)
        .ok_or_else(|| err("no_such_kernel", format!("no kernel {kernel}")))?;
    if !k.is_entry {
        return Err(err(
            "not_an_entry",
            format!("{kernel} is a device function, not a launchable kernel"),
        ));
    }
    let isec = k.info_section.ok_or_else(|| {
        err(
            "no_info_section",
            format!("kernel {kernel} has no .nv.info.{kernel}"),
        )
    })?;
    let elf = &cb.elf;
    let unique = |name: &str| -> Result<Option<usize>, Error> {
        let mut it = (0..elf.sections.len()).filter(|&i| elf.section_name(i) == name);
        let first = it.next();
        if it.next().is_some() {
            return Err(err(
                "unsupported_layout",
                format!("duplicate section {name}"),
            ));
        }
        Ok(first)
    };
    let iname = elf.section_name(isec);
    if unique(&iname)? != Some(isec) {
        return Err(err(
            "unsupported_layout",
            format!("{iname} is not the kernel's info section"),
        ));
    }
    let mname = format!(".nv.merc.nv.info.{kernel}");
    let targets: Vec<(usize, String)> = std::iter::once(Some(isec))
        .chain(std::iter::once(unique(&mname)?))
        .flatten()
        .map(|i| (i, elf.section_name(i)))
        .collect();

    // Cluster records in a global stream would be keyed by symbol, in a
    // layout no NVIDIA toolchain has been seen to emit; refuse rather than
    // guess whether one names this kernel.
    for g in [".nv.info", ".nv.merc.nv.info"] {
        if let Some(gi) = unique(g)? {
            let body = &elf.sections[gi].data;
            let entries = nvinfo::parse_exact(body).map_err(|n| {
                err(
                    "corrupt_nv_info",
                    format!("{g} re-serializes to only {n} of its {} bytes", body.len()),
                )
            })?;
            if let Some(e) = entries.iter().find(|e| {
                matches!(
                    e.attr,
                    attr::EXPLICIT_CLUSTER | attr::CTA_PER_CLUSTER | attr::MAX_CLUSTER_RANK
                )
            }) {
                return Err(err(
                    "unsupported_layout",
                    format!(
                        "{g} holds a cluster record ({}); only per-kernel ones are understood",
                        e.name(nvinfo::Namespace::Info)
                    ),
                ));
            }
        }
    }
    let mut was = None;
    let mut grow = Vec::new();
    for (n, (i, name)) in targets.iter().enumerate() {
        let s = &elf.sections[*i];
        if s.header.is_nobits() || s.header.sh_type == elf::SHT_NULL {
            return Err(err(
                "unsupported_layout",
                format!("{name} has no file bytes"),
            ));
        }
        // `was` reports the kernel's own .nv.info (targets[0]) only.
        let mut seen = None;
        let state = section_state(name, &s.data, kernel, dims, &mut seen)?;
        if n == 0 {
            was = seen;
        }
        if let State::None = state {
            grow.push((*i, name.clone()));
        }
    }
    if grow.is_empty() {
        return Ok(ClusterEdit {
            kernel: kernel.to_string(),
            cluster: dims,
            was,
            sections: Vec::new(),
            bytes: data.to_vec(),
        });
    }
    // No program segment may map a byte this edit touches: a grown section's
    // old range (its data moves away), the section-header entries it
    // rewrites, or anything past the old end of file (the appended data).
    let shoff_u = elf.header.e_shoff;
    let mut touched: Vec<(u64, u64, String)> = Vec::new();
    for (i, name) in &grow {
        let h = &elf.sections[*i].header;
        touched.push((h.sh_offset, h.sh_offset + h.sh_size, name.clone()));
        let e = shoff_u + (*i as u64) * SectionHeader::SIZE as u64;
        touched.push((e + 24, e + 40, format!("the section header of {name}")));
    }
    touched.push((data.len() as u64, u64::MAX, "the end of the file".into()));
    for seg in &elf.segments {
        let (lo, hi) = (seg.p_offset, seg.p_offset.saturating_add(seg.p_filesz));
        if let Some((_, _, what)) = touched.iter().find(|(a, b, _)| lo < *b && *a < hi) {
            return Err(err(
                "unsupported_layout",
                format!("a program segment [{lo:#x}, {hi:#x}) maps {what}; moving it would change the segment"),
            ));
        }
    }

    let recs = cluster_records(dims);
    let mut out = data.to_vec();
    let shoff = elf.header.e_shoff as usize;
    for (i, _) in &grow {
        let s = &elf.sections[*i];
        let align = (s.header.sh_addralign as usize).max(4);
        let off = align_up(out.len(), align);
        out.resize(off, 0);
        out.extend_from_slice(&s.data);
        out.extend_from_slice(&recs);
        let h = shoff + i * SectionHeader::SIZE;
        out[h + 24..h + 32].copy_from_slice(&(off as u64).to_le_bytes());
        out[h + 32..h + 40].copy_from_slice(&((s.data.len() + recs.len()) as u64).to_le_bytes());
    }
    check_result(elf, data, &out, &grow, &recs)?;
    Ok(ClusterEdit {
        kernel: kernel.to_string(),
        cluster: dims,
        was,
        sections: grow.into_iter().map(|(_, n)| n).collect(),
        bytes: out,
    })
}

/// Re-parse the output and prove the edit is only what it claims: the ELF
/// and program headers, every other section header and every section body
/// are unchanged; each grown section is its old body plus the records.
fn check_result(
    before: &Elf,
    before_bytes: &[u8],
    out: &[u8],
    grow: &[(usize, String)],
    recs: &[u8],
) -> Result<(), Error> {
    let bad = |m: String| err("unsupported_layout", format!("self-check failed: {m}"));
    let after = Elf::parse(out).map_err(|e| bad(e.to_string()))?;
    if after.header != before.header || after.segments != before.segments {
        return Err(bad("the ELF or program headers changed".into()));
    }
    for seg in &before.segments {
        let lo = seg.p_offset as usize;
        let hi = lo.saturating_add(seg.p_filesz as usize);
        if out.get(lo..hi) != before_bytes.get(lo..hi) {
            return Err(bad(format!(
                "the bytes a segment maps [{lo:#x}, {hi:#x}) changed"
            )));
        }
    }
    if after.sections.len() != before.sections.len() {
        return Err(bad("the section count changed".into()));
    }
    for (i, (a, b)) in after.sections.iter().zip(&before.sections).enumerate() {
        if grow.iter().any(|(g, _)| *g == i) {
            let mut want = b.data.clone();
            want.extend_from_slice(recs);
            let mut ha = a.header.clone();
            ha.sh_offset = b.header.sh_offset;
            ha.sh_size = b.header.sh_size;
            if a.data != want || ha != b.header {
                return Err(bad(format!(
                    "section {i} is not its old body plus the records"
                )));
            }
        } else if a.header != b.header || a.data != b.data {
            return Err(bad(format!("section {i} changed")));
        }
    }
    Ok(())
}
