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
// Rewritten for CUDA Explorer in 2026. The original cubin.rs listed the .nv.info
// sections of a cubin. This module keeps a cubin that the editor can change and write back.

//! CUDA cubin inspection and metadata-preserving rewriting (`EDITING.md`).

mod relayout;
mod resources;
mod rewrite;
mod validate;

pub use resources::{FrameGrowth, ResourceEdit, FRAME_GROW_ALIGN, FRAME_SIZE_MAX};
pub use rewrite::Instruction;
pub use validate::{OffsetSite, SiteKind};

use std::borrow::Cow;
use std::collections::HashMap;

use crate::elf::{self, Elf, Symbol};
use crate::nvinfo::{self, Entry, KParamInfo, Namespace};

#[derive(Debug)]
pub enum Error {
    Elf(elf::Error),
    NoSuchKernel(String),
    /// A tracked instruction offset had no image under the supplied remap.
    UnmappedOffset {
        kernel: String,
        attr: u8,
        offset: u32,
    },
    /// A live relocation pointer into deleted text has no surviving origin.
    UnmappedAddend {
        kernel: String,
        /// The original text offset the addend resolved to.
        offset: u32,
    },
    /// Provenance requires 16-byte instructions (Volta/sm_70 or newer).
    UnsupportedArch {
        sm: u32,
    },
    /// An edit violates the provenance or instruction-layout contract.
    InvalidEdit {
        kernel: String,
        reason: String,
    },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Elf(e) => write!(f, "elf: {e}"),
            Error::NoSuchKernel(k) => write!(f, "no such kernel: {k}"),
            Error::UnmappedOffset {
                kernel,
                attr,
                offset,
            } => write!(
                f,
                "kernel {kernel}: instruction offset {offset:#x} (attr {attr:#x}) not covered by remap"
            ),
            Error::UnmappedAddend { kernel, offset } => write!(
                f,
                "kernel {kernel}: relocation addend resolves to text offset {offset:#x}, which no surviving instruction claims (pointer into deleted code)"
            ),
            Error::UnsupportedArch { sm } => write!(
                f,
                "provenance rewrite needs {INSTR_BYTES}-byte instructions (sm_70+); cubin is sm_{sm}"
            ),
            Error::InvalidEdit { kernel, reason } => {
                write!(f, "kernel {kernel}: invalid edit: {reason}")
            }
        }
    }
}

impl std::error::Error for Error {}

impl From<elf::Error> for Error {
    fn from(e: elf::Error) -> Self {
        Error::Elf(e)
    }
}

impl From<Error> for std::io::Error {
    fn from(e: Error) -> Self {
        std::io::Error::new(std::io::ErrorKind::InvalidData, format!("cubin: {e}"))
    }
}

pub(crate) type Result<T> = std::result::Result<T, Error>;

/// Volta+ instructions are 16 bytes; byte offsets map by flooring to this size.
pub const INSTR_BYTES: u32 = 16;

/// Low 12-bit instruction opcode on sm_75..=sm_120a.
pub(crate) fn opcode(word: &[u8]) -> u16 {
    u16::from_le_bytes([word[0], word[1]]) & 0x0fff
}

/// A read-only view of one kernel discovered in the cubin.
#[derive(Clone, Debug)]
pub struct KernelInfo {
    pub name: String,
    /// Index of the kernel's `FUNC` symbol in `.symtab`.
    pub sym_index: usize,
    /// Index of the `.text.<kernel>` section.
    pub text_section: usize,
    /// Index of the `.nv.info.<kernel>` section, if present.
    pub info_section: Option<usize>,
    /// Index of the `.nv.constant0.<kernel>` (parameter) bank, if present.
    pub const0_section: Option<usize>,
    /// Index of the `.nv.constant2.<kernel>` (jump table) section, if present.
    pub const2_section: Option<usize>,
    /// Code size in bytes (kernel symbol `st_size` == text `sh_size`).
    pub size: u64,
    /// Launchability is `st_other & STO_CUDA_ENTRY`; `-rdc` device functions also have `.text` sections.
    pub is_entry: bool,
    /// Registers used, from `EIATTR_REGCOUNT` in the global `.nv.info`.
    pub regcount: Option<u32>,
    /// Stack frame size, from `EIATTR_FRAME_SIZE`.
    pub frame_size: Option<u32>,
    /// Parameters, decoded from `EIATTR_KPARAM_INFO` (ordered by ordinal).
    pub params: Vec<KParamInfo>,
}

/// Refuse two `.text.<name>` sections with one kernel name, as `kernels` decodes names. A kernel's
/// other sections are found by its name, so copies share one `.nv.info.<name>` and `kernels` decoded
/// its parameters once per copy: sections times parameters, gigabytes from a few megabytes. ptxas never
/// writes two. Every section's name is charged too, because `kernels` decodes and keeps them all: at
/// most 64 times the file, which a real name table (each name stored once, a few sharing a suffix)
/// never approaches, while sections naming one long string would cost sections times its length.
fn check_kernel_names(elf: &Elf, input_len: usize) -> Result<()> {
    let refuse = |why: String| Err(Error::Elf(elf::Error::Unsupported(why)));
    let budget = input_len.saturating_mul(64);
    let mut read = 0usize;
    let mut first: HashMap<Cow<'_, str>, usize> = HashMap::new();
    for i in 0..elf.sections.len() {
        let raw = elf.section_name_bytes(i);
        read = read.saturating_add(raw.len());
        if read > budget {
            return refuse(format!(
                "the section names, read up to section {i}, add up to more than 64 times the file's \
                 {input_len} bytes"
            ));
        }
        if !raw.starts_with(b".text.") {
            continue;
        }
        let name = String::from_utf8_lossy(raw);
        if let Some(&j) = first.get(&name) {
            let shown: String = name.chars().take(80).collect();
            return refuse(format!("sections {j} and {i} are both named {shown:?}"));
        }
        first.insert(name, i);
    }
    Ok(())
}

/// A high-level, modifiable cubin.
#[derive(Clone, Debug)]
pub struct Cubin {
    pub elf: Elf,
}

impl Cubin {
    pub(crate) fn require_editable(&self) -> Result<()> {
        crate::suspended::require_editable(self.target_sm()).map_err(elf::Error::Unsupported)?;
        Ok(())
    }

    /// The SM the edit gates judge: [`Self::sm_arch`], unless the notes record a CUDA-only target
    /// ([`crate::suspended::target_sm`]).
    pub(crate) fn target_sm(&self) -> u32 {
        let notes = |name: &str| -> Vec<&[u8]> {
            let named = |i: usize| self.elf.section_name_str(i) == name;
            let sections = self.elf.sections.iter().enumerate();
            sections
                .filter(|&(i, sec)| sec.sh_type() != elf::SHT_NOBITS && named(i))
                .map(|(_, sec)| &sec.data[..])
                .collect()
        };
        let (cuinfo, tkinfo) = (notes(".note.nv.cuinfo"), notes(".note.nv.tkinfo"));
        crate::suspended::target_sm(self.sm_arch(), &cuinfo, &tkinfo)
    }

    /// Publish the edited model only after all operation-specific checks pass.
    pub(crate) fn transaction<T, E>(
        &mut self,
        edit: impl FnOnce(&mut Self) -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E> {
        let mut work = self.clone();
        let result = edit(&mut work)?;
        *self = work;
        Ok(result)
    }

    pub fn parse(data: &[u8]) -> Result<Cubin> {
        let parsed = Elf::parse(data)?;
        // A symbol in a section numbered 0xff00 or higher keeps its real index in `.symtab_shndx`, which
        // this crate neither reads nor rewrites. Every edit compares `st_shndx` with a section index, so
        // such a cubin is refused here and never edited with stale symbol sizes and addends.
        if parsed.symbols().iter().any(|s| s.st_shndx == elf::SHN_XINDEX) {
            return Err(Error::Elf(elf::Error::Unsupported(
                "a symbol's section index is in .symtab_shndx (SHN_XINDEX), which is not read".into(),
            )));
        }
        check_kernel_names(&parsed, data.len())?;
        Ok(Cubin { elf: parsed })
    }

    /// No-edit serialization is byte-exact; modifier methods relayout their edits.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.elf.to_bytes()
    }

    /// [`Cubin::to_bytes`], or an error when the layout cannot be serialized; what writers use.
    pub fn try_to_bytes(&self) -> Result<Vec<u8>> {
        Ok(self.elf.try_to_bytes()?)
    }

    /// SM architecture, e.g. 90.
    pub fn sm_arch(&self) -> u32 {
        self.elf.header.sm_arch()
    }

    fn kernel_params(&self, info_section: Option<usize>) -> Vec<KParamInfo> {
        let mut params = Vec::new();
        if let Some(isec) = info_section {
            for e in nvinfo::iter_raw(&self.elf.sections[isec].data)
                .map_while(std::result::Result::ok)
            {
                if e.attr == nvinfo::attr::KPARAM_INFO {
                    if let Some(p) = KParamInfo::parse(e.payload) {
                        params.push(p);
                    }
                }
            }
            params.sort_by_key(|p| p.ordinal);
        }
        params
    }

    fn global_kernel_attrs(&self, sym_index: u32) -> (Option<u32>, Option<u32>) {
        let Some(gi) = self.elf.find_section(".nv.info") else {
            return (None, None);
        };
        let mut regcount = None;
        let mut frame_size = None;
        for e in
            nvinfo::iter_raw(&self.elf.sections[gi].data).map_while(std::result::Result::ok)
        {
            if (e.attr == nvinfo::attr::REGCOUNT || e.attr == nvinfo::attr::FRAME_SIZE)
                && e.fmt == nvinfo::EiFmt::Sval
            {
                if let (Some(sym), Some(val)) = (e.u32_word(0), e.u32_word(1)) {
                    if sym == sym_index {
                        if e.attr == nvinfo::attr::REGCOUNT {
                            regcount = Some(val);
                        } else {
                            frame_size = Some(val);
                        }
                    }
                }
            }
        }
        (regcount, frame_size)
    }

    fn build_kernel_info(
        &self,
        name: String,
        text_section: usize,
        is_entry: bool,
        regcount: Option<u32>,
        frame_size: Option<u32>,
        find: &dyn Fn(&str) -> Option<usize>,
    ) -> KernelInfo {
        let sym_index = (self.elf.sections[text_section].header.sh_info & 0x00ff_ffff) as usize;
        let info_section = find(&format!(".nv.info.{name}"));
        let const0_section = find(&format!(".nv.constant0.{name}"));
        let const2_section = find(&format!(".nv.constant2.{name}"));
        let size = self.elf.sections[text_section].header.sh_size;
        let params = self.kernel_params(info_section);
        KernelInfo {
            name,
            sym_index,
            text_section,
            info_section,
            const0_section,
            const2_section,
            size,
            is_entry,
            regcount,
            frame_size,
            params,
        }
    }

    /// All kernels, in `.text` section order.
    pub fn kernels(&self) -> Vec<KernelInfo> {
        let symbols = self.elf.symbols();
        let mut regcount: HashMap<u32, u32> = HashMap::new();
        let mut frame_size: HashMap<u32, u32> = HashMap::new();
        if let Some(gi) = self.elf.find_section(".nv.info") {
            for e in
                nvinfo::iter_raw(&self.elf.sections[gi].data).map_while(std::result::Result::ok)
            {
                if let (Some(sym), Some(val)) = (e.u32_word(0), e.u32_word(1)) {
                    match e.attr {
                        nvinfo::attr::REGCOUNT => {
                            regcount.insert(sym, val);
                        }
                        nvinfo::attr::FRAME_SIZE => {
                            frame_size.insert(sym, val);
                        }
                        _ => {}
                    }
                }
            }
        }
        // One pass over the section names answers every kernel's lookups: a name's first section
        // wins, matching `find_section`, while avoiding quadratic scans on multi-thousand-kernel
        // libraries. Lossy decoding preserves a prefix match for non-UTF-8 section names.
        let names: Vec<Cow<'_, str>> = (0..self.elf.sections.len())
            .map(|i| self.elf.section_name_str(i))
            .collect();
        let first: HashMap<&str, usize> = names
            .iter()
            .enumerate()
            .rev()
            .map(|(i, n)| (n.as_ref(), i))
            .collect();
        let find = |name: &str| first.get(name).copied();
        let mut out = Vec::new();
        for (i, name) in names.iter().enumerate() {
            let Some(kname) = name.strip_prefix(".text.") else {
                continue;
            };
            let sym_index = (self.elf.sections[i].header.sh_info & 0x00ff_ffff) as usize;
            let is_entry = symbols
                .get(sym_index)
                .is_some_and(|s| s.st_other & 0x10 != 0);
            out.push(self.build_kernel_info(
                kname.to_string(),
                i,
                is_entry,
                regcount.get(&(sym_index as u32)).copied(),
                frame_size.get(&(sym_index as u32)).copied(),
                &find,
            ));
        }
        out
    }

    /// One kernel by name, without building every other kernel's info as `kernels` does.
    pub fn kernel(&self, name: &str) -> Option<KernelInfo> {
        let text_section = self.elf.find_section(&format!(".text.{name}"))?;
        let sym_index = (self.elf.sections[text_section].header.sh_info & 0x00ff_ffff) as usize;
        let is_entry = self
            .elf
            .symbol(sym_index)
            .is_some_and(|s| s.st_other & 0x10 != 0);
        let (regcount, frame_size) = self.global_kernel_attrs(sym_index as u32);
        let find = |section: &str| self.elf.find_section(section);
        Some(self.build_kernel_info(
            name.to_string(),
            text_section,
            is_entry,
            regcount,
            frame_size,
            &find,
        ))
    }

    /// Parse the entries of a `.nv.info*` / `.nv.compat` section by index.
    pub fn nvinfo_entries(&self, section_idx: usize) -> Vec<Entry> {
        nvinfo::parse(&self.elf.sections[section_idx].data)
    }

    /// Edits require an exact attribute stream; accepting the lenient parser's prefix would drop metadata.
    pub(crate) fn nvinfo_entries_for_edit(
        &self,
        section_idx: usize,
        kernel: &str,
    ) -> Result<Vec<Entry>> {
        nvinfo::parse_exact(&self.elf.sections[section_idx].data).map_err(|ok| Error::InvalidEdit {
            kernel: kernel.to_string(),
            reason: format!(
                "{} does not re-serialize to its own bytes (only the first {ok} do: a \
                 truncated entry or an unknown format byte), so its offset attributes, \
                 the jump-table records included, cannot be rewritten",
                self.elf.section_name_str(section_idx)
            ),
        })
    }

    /// Namespace for a section index.
    pub fn nvinfo_namespace(&self, section_idx: usize) -> Namespace {
        Namespace::for_section(&self.elf.section_name_str(section_idx))
    }

    /// Replace a section's body, updating its `sh_size`. Does **not** relayout.
    pub fn set_section_data(&mut self, section_idx: usize, data: Vec<u8>) {
        let s = &mut self.elf.sections[section_idx];
        s.header.sh_size = data.len() as u64;
        s.data = data;
    }

    /// Swap a section's body with `data`, updating `sh_size` and returning the previous bytes.
    pub(crate) fn replace_section_data(&mut self, section_idx: usize, data: Vec<u8>) -> Vec<u8> {
        let s = &mut self.elf.sections[section_idx];
        s.header.sh_size = data.len() as u64;
        std::mem::replace(&mut s.data, data)
    }

    /// Checked write-back of `.nv.info*` entries; rejects payloads exceeding 65,535 bytes.
    pub fn try_set_nvinfo_entries(
        &mut self,
        section_idx: usize,
        entries: &[Entry],
    ) -> std::result::Result<(), nvinfo::NvInfoError> {
        let bytes = nvinfo::try_serialize(entries)?;
        self.set_section_data(section_idx, bytes);
        Ok(())
    }

    pub(crate) fn set_nvinfo_entries_for(
        &mut self,
        section_idx: usize,
        entries: &[Entry],
        kernel: &str,
    ) -> Result<()> {
        self.try_set_nvinfo_entries(section_idx, entries)
            .map_err(|e| Error::InvalidEdit {
                kernel: kernel.to_string(),
                reason: e.to_string(),
            })
    }

    /// Write back the entries of a `.nv.info*` section.
    pub fn set_nvinfo_entries(&mut self, section_idx: usize, entries: &[Entry]) {
        let bytes = nvinfo::serialize(entries);
        self.set_section_data(section_idx, bytes);
    }

    /// Mutate one symbol in place (re-encodes the symbol table bytes).
    pub fn set_symbol(&mut self, sym_index: usize, sym: &Symbol) {
        let Some(si) = self.elf.symtab_index() else {
            return;
        };
        let Some(off) = sym_index.checked_mul(Symbol::SIZE) else {
            return;
        };
        let Some(end) = off.checked_add(Symbol::SIZE) else {
            return;
        };
        if let Some(dst) = self.elf.sections[si].data.get_mut(off..end) {
            sym.write(dst);
        }
    }

    /// Rewrite the whole symbol table from `syms` (same count as parsed).
    pub fn set_symbols(&mut self, syms: &[Symbol]) {
        let Some(si) = self.elf.symtab_index() else {
            return;
        };
        let mut data = vec![0u8; syms.len() * Symbol::SIZE];
        for (i, s) in syms.iter().enumerate() {
            s.write(&mut data[i * Symbol::SIZE..(i + 1) * Symbol::SIZE]);
        }
        self.set_section_data(si, data);
    }
}
