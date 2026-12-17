// Copyright 2023 Vivek Panyam
// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Rewritten for CUDA Explorer in 2026 from the cuobjdump-style formatter in the
// original tests/cuobjdump.rs. It renders this crate's own types and follows CUDA 13.5 output.

//! Textual renderer matching CUDA 13.5 `cuobjdump -elf` output
//! for per-kernel `.nv.info.<kernel>` sections.

use std::borrow::Cow;
use std::fmt::Write;

use crate::cubin::Cubin;
use crate::nvinfo::{self, attr, EiFmt, KParamInfo, KParamInfoV2, Namespace, RawEntry};

/// The JSON string escaper's old path, kept for callers written against `format::json_string`.
pub use crate::json::json_string;

/// Render every `.nv.info.<kernel>` section of `cubin` in `cuobjdump -elf` format.
pub fn cuobjdump_kernel_info(cubin: &Cubin) -> String {
    let mut out = String::new();
    for i in 0..cubin.elf.sections.len() {
        let name = cubin.elf.section_name_str(i);
        if !name.starts_with(".nv.info.") {
            continue;
        }
        render_section(cubin, i, &name, &mut out);
    }
    out
}

fn render_section(cubin: &Cubin, idx: usize, name: &str, out: &mut String) {
    let ns = Namespace::for_section(name);
    let _ = writeln!(out, "{name}");
    for (i, e) in nvinfo::iter_raw(&cubin.elf.sections[idx].data)
        .map_while(Result::ok)
        .enumerate()
    {
        // cuobjdump formats the 1-based decimal index inside `<0x...>`.
        let _ = writeln!(out, "\t<0x{}>", i + 1);
        let _ = writeln!(out, "\tAttribute:\t{}", e.name(ns));
        let _ = writeln!(out, "\tFormat:\t{}", e.fmt.name());
        render_value(cubin, &e, out);
    }
    let _ = writeln!(out);
    let _ = writeln!(out);
}

fn render_value(cubin: &Cubin, e: &RawEntry<'_>, out: &mut String) {
    match e.fmt {
        EiFmt::Nval => {}
        EiFmt::Bval => {
            let _ = writeln!(out, "\tValue:\t{:#x}", e.h_value());
        }
        EiFmt::Hval => {
            let v = e.h_value();
            match e.attr {
                attr::MERCURY_ISA_VERSION => {
                    let _ = writeln!(out, "\tValue:\t{}.{}", v >> 8, v & 0xff);
                }
                attr::NVSAL_SW_WAR => {
                    let _ = writeln!(out, "\tValue:\t {v:#x}");
                }
                _ => {
                    let _ = writeln!(out, "\tValue:\t{v:#x}");
                }
            }
        }
        EiFmt::Sval => render_sval(cubin, e, out),
    }
}

fn render_sval(cubin: &Cubin, e: &RawEntry<'_>, out: &mut String) {
    match e.attr {
        attr::KPARAM_INFO => {
            if let Some(p) = KParamInfo::parse(e.payload) {
                let space_kind = if p.is_cbank { "CBANK" } else { "SMEM" };
                let _ = writeln!(
                    out,
                    "\tValue:\tIndex : {:#x}\tOrdinal : {:#x}\tOffset  : {:#x}\tSize    : {:#x}",
                    p.index, p.ordinal, p.offset, p.size_bytes
                );
                let _ = writeln!(
                    out,
                    "\t\tPointee's logAlignment : {:#x}\tSpace : {:#x}\tcbank : {:#x}\tParameter Space : {}\t",
                    p.log_alignment, p.space, p.cbank, space_kind
                );
            }
        }
        // Any other payload size falls through to the raw words below, as it did before the rewrite.
        attr::KPARAM_INFO_V2 if e.payload.len() == 12 => {
            if let Some(p) = KParamInfoV2::parse(e.payload) {
                let _ = writeln!(
                    out,
                    "\tValue:\tIndex : {:#x}\tOrdinal : {:#x}\tOffset  : {:#x}\tSize    : {:#x}",
                    p.index, p.ordinal, p.offset, p.size_bytes
                );
                let _ = writeln!(
                    out,
                    "\t\tPointee's logAlignment : {:#x}\tSpace : {:#x}\t",
                    p.log_alignment, p.space
                );
            }
        }
        attr::EXTERNS => {
            let idx = e.u32_word(0).unwrap_or(0);
            let sym_name = cubin
                .elf
                .symbol(idx as usize)
                .map(|s| cubin.elf.symbol_name(&s))
                .unwrap_or_default();
            let _ = writeln!(out, "\tValue:\texterns:\t{sym_name}({idx:#x})\t");
        }
        attr::LANGUAGE => {
            let code = e.u32_word(0).unwrap_or(0);
            let lang: Cow<'static, str> = match code {
                3 => Cow::Borrowed("PTX"),
                other => Cow::Owned(other.to_string()),
            };
            let _ = writeln!(out, "\tValue:\tLanguage:\t {lang}");
            let _ = writeln!(out);
        }
        attr::INDIRECT_BRANCH_TARGETS => {
            let _ = writeln!(out, "\tValue:\t");
            for b in nvinfo::parse_indirect_branch_targets(e.payload) {
                let _ = writeln!(
                    out,
                    "\t\tOffset of Indirect Branch: {:#x}\t Number of targets: {}",
                    b.branch_offset,
                    b.targets.len()
                );
                let _ = write!(out, "\t\tTargets: ");
                for t in &b.targets {
                    let _ = write!(out, "{t:#x} ");
                }
                let _ = writeln!(out);
                let _ = writeln!(out);
            }
        }
        attr::ANNOTATIONS => {
            let _ = write!(out, "\tValue:\t");
            for (i, pair) in e.payload.chunks_exact(8).enumerate() {
                let k = u32::from_le_bytes([pair[0], pair[1], pair[2], pair[3]]);
                let off = u32::from_le_bytes([pair[4], pair[5], pair[6], pair[7]]);
                let kind: Cow<'static, str> = match k {
                    1 => Cow::Borrowed("SpillRefill"),
                    other => Cow::Owned(other.to_string()),
                };
                if i == 0 {
                    let _ = writeln!(out, "{kind} : \tOffset : {off:#x}");
                } else {
                    let _ = writeln!(out, "\t\t{kind} : \tOffset : {off:#x}");
                }
            }
        }
        attr::ATOM16_EMUL_INSTR_REG_MAP => {
            let _ = write!(out, "\tValue:\t");
            for pair in e.payload.chunks_exact(8) {
                let a = u32::from_le_bytes([pair[0], pair[1], pair[2], pair[3]]);
                let b = u32::from_le_bytes([pair[4], pair[5], pair[6], pair[7]]);
                let _ = write!(out, "({a:#x}, {b})  ");
            }
            let _ = writeln!(out);
        }
        _ => {
            let _ = write!(out, "\tValue:\t");
            for v in e.u32_words() {
                let _ = write!(out, "{v:#x} ");
            }
            let _ = writeln!(out);
        }
    }
}
