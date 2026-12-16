// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

use std::io;
use std::path::Path;

use crate::elf::{Elf, EM_CUDA};
use crate::fatbin;
use crate::json::json_string;

/// FNV-1a detects input drift; it is not a cryptographic identity.
pub fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

macro_rules! wire_enum {
    ($(#[$doc:meta])* $name:ident { $($(#[$variant_doc:meta])* $variant:ident => $wire:literal),+ $(,)? }) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum $name { $($(#[$variant_doc])* $variant,)+ }
        impl $name {
            pub fn as_str(self) -> &'static str {
                match self { $(Self::$variant => $wire,)+ }
            }
            pub(super) fn parse(wire: &str) -> Option<Self> {
                match wire { $($wire => Some(Self::$variant),)+ _ => None }
            }
        }
    };
}

wire_enum! {
    /// Fatbin payload compression; LZ4 edits refuse because no compressor is shipped.
    Compression { None => "none", Lz4 => "lz4", Zstd => "zstd" }
}

impl Compression {
    pub(super) fn from_flags(flags: u64) -> Compression {
        if flags & fatbin::FLAG_COMPRESS_ZSTD != 0 {
            Self::Zstd
        } else if flags & fatbin::FLAG_COMPRESS_LZ4 != 0 {
            Self::Lz4
        } else {
            Self::None
        }
    }
}

wire_enum! {
    InputKind {
        /// Non-CUDA ELF with registered fatbin wrappers.
        HostElf => "host-elf",
        /// Raw fatbin (magic 0xBA55ED50).
        Fatbin => "fatbin",
        /// CUDA ELF (e_machine 190).
        Cubin => "cubin",
    }
}

/// CUDA ELF e_machine=190 identifies cubins; host ELF requires registered .nvFatBinSegment wrappers.
pub fn detect_kind(data: &[u8]) -> Option<InputKind> {
    if fatbin::is_fatbin(data) {
        return Some(InputKind::Fatbin);
    }
    if data.len() >= 20 && &data[0..4] == b"\x7fELF" {
        let machine = u16::from_le_bytes([data[18], data[19]]);
        if machine == EM_CUDA {
            return Some(InputKind::Cubin);
        }
        // the strict scan accepts exactly what `Elf::parse` accepts, so a host binary the
        // later parse would refuse is not called one here
        if let Ok(elf) = Elf::scan_headers_strict(data) {
            if elf.find_section(".nvFatBinSegment").is_some() {
                return Some(InputKind::HostElf);
            }
        }
    }
    None
}

/// One editable kernel inside a dumped cubin.
#[derive(Clone, Debug)]
pub struct KernelRecord {
    pub name: String,
    /// Relative path of the raw-bytes file under the cubin's directory.
    pub bin: String,
    /// Original `.text.<kernel>` length in bytes.
    pub orig_len: u64,
}

/// One cubin slot: where it lives in the input and how to write it back.
#[derive(Clone, Debug)]
pub struct CubinRecord {
    pub idx: usize,
    /// Directory (relative to the dump dir) holding this cubin's files.
    pub dir: String,
    /// Absolute byte offset of the containing fatbin within the input file (0
    /// for a raw cubin/fatbin).
    pub fatbin_offset: u64,
    /// Index of this cubin among the *ELF* entries of its fatbin.
    pub elf_index: usize,
    /// Absolute byte offset of the cubin payload within the input file.
    pub payload_offset: u64,
    /// Padded slot capacity for in-place writeback (`u64::MAX` for a raw cubin,
    /// which owns the whole file).
    pub slot_size: u64,
    pub compression: Compression,
    pub sm: u32,
    /// True (uncompressed) cubin length.
    pub cubin_len: u64,
    pub kernels: Vec<KernelRecord>,
}

/// Tab-separated manifest, keyed by each row's first field; apply consumes the recorded original input.
#[derive(Clone, Debug)]
pub struct Manifest {
    pub input_path: String,
    pub input_len: u64,
    pub input_fnv1a: u64,
    pub kind: InputKind,
    pub cubins: Vec<CubinRecord>,
}

/// One editable kernel row derived from a [`Manifest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EditableKernel {
    pub cubin_idx: usize,
    pub cubin_dir: String,
    pub sm: u32,
    pub kernel_name: String,
    /// Path to `<kernel>.bin`, relative to the dump directory.
    pub bin: String,
}

impl Manifest {
    pub fn to_text(&self) -> String {
        let mut s = String::new();
        s.push_str("#cuda-edit manifest v1\n");
        s.push_str(&format!("@input\t{}\n", self.input_path));
        s.push_str(&format!("@len\t{}\n", self.input_len));
        s.push_str(&format!("@fnv1a\t{:016x}\n", self.input_fnv1a));
        s.push_str(&format!("@kind\t{}\n", self.kind.as_str()));
        s.push_str("# cubin\tidx\tdir\tfatbin_offset\telf_index\tpayload_offset\tslot_size\tcompression\tsm\tcubin_len\n");
        s.push_str("# kernel\tcubin_idx\tname\tbin\torig_len\n");
        for c in &self.cubins {
            s.push_str(&format!(
                "cubin\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                c.idx,
                c.dir,
                c.fatbin_offset,
                c.elf_index,
                c.payload_offset,
                c.slot_size,
                c.compression.as_str(),
                c.sm,
                c.cubin_len
            ));
            for k in &c.kernels {
                s.push_str(&format!(
                    "kernel\t{}\t{}\t{}\t{}\n",
                    c.idx, k.name, k.bin, k.orig_len
                ));
            }
        }
        s
    }

    pub fn to_json(&self) -> String {
        let mut s = String::new();
        s.push_str("{\n");
        s.push_str("  \"version\": 1,\n");
        s.push_str("  \"input\": {\n");
        s.push_str(&format!(
            "    \"path\": {},\n",
            json_string(&self.input_path)
        ));
        s.push_str(&format!("    \"len\": {},\n", self.input_len));
        s.push_str(&format!("    \"fnv1a\": \"{:016x}\",\n", self.input_fnv1a));
        s.push_str(&format!(
            "    \"kind\": {}\n",
            json_string(self.kind.as_str())
        ));
        s.push_str("  },\n");
        s.push_str("  \"cubins\": [\n");
        for (ci, c) in self.cubins.iter().enumerate() {
            s.push_str("    {\n");
            s.push_str(&format!("      \"idx\": {},\n", c.idx));
            s.push_str(&format!("      \"dir\": {},\n", json_string(&c.dir)));
            s.push_str(&format!("      \"fatbin_offset\": {},\n", c.fatbin_offset));
            s.push_str(&format!("      \"elf_index\": {},\n", c.elf_index));
            s.push_str(&format!(
                "      \"payload_offset\": {},\n",
                c.payload_offset
            ));
            s.push_str(&format!("      \"slot_size\": {},\n", c.slot_size));
            s.push_str(&format!(
                "      \"compression\": {},\n",
                json_string(c.compression.as_str())
            ));
            s.push_str(&format!("      \"sm\": {},\n", c.sm));
            s.push_str(&format!("      \"cubin_len\": {},\n", c.cubin_len));
            s.push_str("      \"kernels\": [\n");
            for (ki, k) in c.kernels.iter().enumerate() {
                s.push_str("        {");
                s.push_str(&format!("\"name\": {}, ", json_string(&k.name)));
                s.push_str(&format!("\"bin\": {}, ", json_string(&k.bin)));
                s.push_str(&format!("\"orig_len\": {}", k.orig_len));
                s.push('}');
                if ki + 1 != c.kernels.len() {
                    s.push(',');
                }
                s.push('\n');
            }
            s.push_str("      ]\n");
            s.push_str("    }");
            if ci + 1 != self.cubins.len() {
                s.push(',');
            }
            s.push('\n');
        }
        s.push_str("  ]\n");
        s.push_str("}\n");
        s
    }

    pub fn editable_kernels(&self) -> Vec<EditableKernel> {
        let mut out = Vec::new();
        for c in &self.cubins {
            for k in &c.kernels {
                out.push(EditableKernel {
                    cubin_idx: c.idx,
                    cubin_dir: c.dir.clone(),
                    sm: c.sm,
                    kernel_name: k.name.clone(),
                    bin: format!("{}/{}", c.dir, k.bin),
                });
            }
        }
        out
    }

    pub fn editable_kernels_json(&self) -> String {
        let kernels = self.editable_kernels();
        let mut s = String::new();
        s.push_str("[\n");
        for (i, k) in kernels.iter().enumerate() {
            s.push_str("  {");
            s.push_str(&format!("\"cubin_idx\": {}, ", k.cubin_idx));
            s.push_str(&format!("\"cubin_dir\": {}, ", json_string(&k.cubin_dir)));
            s.push_str(&format!("\"sm\": {}, ", k.sm));
            s.push_str(&format!("\"kernel\": {}, ", json_string(&k.kernel_name)));
            s.push_str(&format!("\"bin\": {}", json_string(&k.bin)));
            s.push('}');
            if i + 1 != kernels.len() {
                s.push(',');
            }
            s.push('\n');
        }
        s.push_str("]\n");
        s
    }

    pub fn parse(text: &str) -> io::Result<Manifest> {
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, format!("manifest: {m}"));
        let mut input_path = None;
        let mut input_len = None;
        let mut input_fnv1a = None;
        let mut kind = None;
        let mut cubins: Vec<CubinRecord> = Vec::new();
        for line in text.lines() {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let f: Vec<&str> = line.split('\t').collect();
            match f[0] {
                "@input" => input_path = Some(f.get(1).copied().unwrap_or("").to_string()),
                "@len" => input_len = f.get(1).and_then(|x| x.parse().ok()),
                "@fnv1a" => input_fnv1a = f.get(1).and_then(|x| u64::from_str_radix(x, 16).ok()),
                "@kind" => kind = f.get(1).and_then(|x| InputKind::parse(x)),
                "cubin" => {
                    if f.len() < 10 {
                        return Err(bad("short cubin line"));
                    }
                    if !is_safe_rel_path(f[2]) {
                        return Err(bad("unsafe cubin dir"));
                    }
                    cubins.push(CubinRecord {
                        idx: f[1].parse().map_err(|_| bad("cubin idx"))?,
                        dir: f[2].to_string(),
                        fatbin_offset: f[3].parse().map_err(|_| bad("fatbin_offset"))?,
                        elf_index: f[4].parse().map_err(|_| bad("elf_index"))?,
                        payload_offset: f[5].parse().map_err(|_| bad("payload_offset"))?,
                        slot_size: f[6].parse().map_err(|_| bad("slot_size"))?,
                        compression: Compression::parse(f[7]).ok_or_else(|| bad("compression"))?,
                        sm: f[8].parse().map_err(|_| bad("sm"))?,
                        cubin_len: f[9].parse().map_err(|_| bad("cubin_len"))?,
                        kernels: Vec::new(),
                    });
                }
                "kernel" => {
                    if f.len() < 5 {
                        return Err(bad("short kernel line"));
                    }
                    if !is_safe_rel_path(f[3]) {
                        return Err(bad("unsafe kernel bin path"));
                    }
                    let cidx: usize = f[1].parse().map_err(|_| bad("kernel cubin_idx"))?;
                    let rec = cubins
                        .iter_mut()
                        .find(|c| c.idx == cidx)
                        .ok_or_else(|| bad("kernel before its cubin"))?;
                    rec.kernels.push(KernelRecord {
                        name: f[2].to_string(),
                        bin: f[3].to_string(),
                        orig_len: f[4].parse().map_err(|_| bad("orig_len"))?,
                    });
                }
                _ => {}
            }
        }
        Ok(Manifest {
            input_path: input_path.ok_or_else(|| bad("missing @input"))?,
            input_len: input_len.ok_or_else(|| bad("missing @len"))?,
            input_fnv1a: input_fnv1a.ok_or_else(|| bad("missing @fnv1a"))?,
            kind: kind.ok_or_else(|| bad("missing @kind"))?,
            cubins,
        })
    }
}

/// Load the text manifest from a dump directory.
pub fn load_manifest(dir: &Path) -> io::Result<Manifest> {
    Manifest::parse(&std::fs::read_to_string(dir.join("manifest.txt"))?)
}

/// Stem cap leaves room under 255 bytes for .bin/.map/.sass and temporary suffixes.
pub const KERNEL_STEM_MAX: usize = 128;
/// Bytes of the sanitized name a capped stem keeps before `_<hash>`.
pub const KERNEL_STEM_PREFIX: usize = 80;

/// Short sanitized names are unchanged; long names use STEM_PREFIX bytes + '_' + low-32-bit FNV hex.
/// The manifest records the stem; consumers must not rederive it. Twin: rsi_core.names.
pub fn kernel_file_stem(name: &str) -> String {
    let s = sanitize(name);
    if s.len() <= KERNEL_STEM_MAX {
        return s;
    }
    let mut cut = KERNEL_STEM_PREFIX;
    while !s.is_char_boundary(cut) {
        cut -= 1;
    }
    format!("{}_{:08x}", &s[..cut], fnv1a(name.as_bytes()) as u32)
}

/// Replace path-hostile characters in a kernel name so it is a safe filename.
pub(super) fn sanitize(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '_' || c == '.' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn is_safe_rel_path(s: &str) -> bool {
    use std::path::Component;
    if s.is_empty() || s.bytes().any(|b| b == 0 || b == b'\\' || b == b'\r' || b == b'\n') {
        return false;
    }
    Path::new(s)
        .components()
        .all(|c| matches!(c, Component::Normal(_)))
}

#[cfg(test)]
mod kernel_file_stem_tests {
    use super::{kernel_file_stem, KERNEL_STEM_MAX};

    /// Golden stem hashes agree with rsi_core.names; cap boundaries retain the 80-byte prefix.
    #[test]
    fn caps_long_names_and_keeps_short_ones() {
        assert_eq!(kernel_file_stem("a::b<c>(int)"), "a__b_c__int_");
        let edge = "x".repeat(KERNEL_STEM_MAX);
        assert_eq!(kernel_file_stem(&edge), edge);
        let over = "x".repeat(KERNEL_STEM_MAX + 1);
        assert_eq!(
            kernel_file_stem(&over),
            format!("{}_324d7507", "x".repeat(80))
        );
        let mangled = format!("_Z{}", "N".repeat(200));
        assert_eq!(
            kernel_file_stem(&mangled),
            format!("_Z{}_0afbda6c", "N".repeat(78))
        );
        // A multi-byte character straddling the cut is dropped whole.
        let wide = format!("{}é{}", "y".repeat(79), "z".repeat(100));
        assert!(kernel_file_stem(&wide).starts_with(&format!("{}_", "y".repeat(79))));
    }
}
