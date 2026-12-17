//! Compact binary loader and lookup tables for `pred_floors` Layer-1 quantile lift (`#6047 the reported case`).
//!
//! Mirrors Python `predict_stall.py::_quantile_lift` (`predq`, `cellq`, `pred11q`, `cell11q`,
//! `midq`, `coarseq`, `winmidq`, `wincoarseq`) over a zero-allocation `PFBIN002` binary file
//! written per-context by `sched_rs_bridge.py` and verified fail-closed in `TimingDb`.

use ahash::AHashMap;
use sass_ir::Arch;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

pub const PFBIN_MAGIC: &[u8; 8] = b"PFBIN002";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PredFloorsKnobs {
    pub floor_minsup: u32,
    pub lift_margin: u8,
    pub skip_dom_eps: bool,
    /// Numerator / 1000 for `LIFT_DOM` (e.g. `0.9 -> 900`).
    pub lift_dom_milli: u16,
    pub winq: bool,
}

impl Default for PredFloorsKnobs {
    fn default() -> Self {
        Self {
            floor_minsup: 5,
            lift_margin: 0,
            skip_dom_eps: true,
            lift_dom_milli: 900,
            winq: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PfKey13 {
    pub fsig_id: u32,
    pub next_id: u32,
    pub prev_id: u32,
    pub next2_id: u32,
    pub prev2_id: u32,
    /// Bit 0: `yld0`, 1: `has_wb`, 2: `has_rb`, 3: `has_wait`, 4: `wide`,
    /// 5..=6: `(wsb + 1)` (`0 => -1, 1 => 0, 2 => 1`),
    /// 7..=14: four 2-bit slots for `yld_vec` (`0 => -1, 1 => 0, 2 => 1`).
    pub flags: u16,
}

impl PfKey13 {
    #[inline]
    pub fn encode_flags(
        yld0: bool,
        has_wb: bool,
        has_rb: bool,
        has_wait: bool,
        wide: bool,
        yv: [i8; 4],
        wsb: i8,
    ) -> u16 {
        let mut f = 0u16;
        if yld0 {
            f |= 1 << 0;
        }
        if has_wb {
            f |= 1 << 1;
        }
        if has_rb {
            f |= 1 << 2;
        }
        if has_wait {
            f |= 1 << 3;
        }
        if wide {
            f |= 1 << 4;
        }
        let w = match wsb {
            0 => 1u16,
            1 => 2u16,
            _ => 0u16,
        };
        f |= (w & 3) << 5;
        for (idx, &v) in yv.iter().enumerate() {
            let code = match v {
                0 => 1u16,
                1 => 2u16,
                _ => 0u16,
            };
            f |= (code & 3) << (7 + idx * 2);
        }
        f
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PfPred13Key {
    pub key: PfKey13,
    pub pred: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PfKey11 {
    pub fsig_id: u32,
    pub next_id: u32,
    pub prev_id: u32,
    pub next2_id: u32,
    pub prev2_id: u32,
    /// Low 5 bits: `yld0 | has_wb | has_rb | has_wait | wide`.
    pub flags5: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PfPred11Key {
    pub key: PfKey11,
    pub pred: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PfKey9 {
    pub fsig_id: u32,
    pub next_id: u32,
    pub prev_id: u32,
    pub flags5: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PfCoarseKey {
    pub root_id: u32,
    pub next_id: u32,
    pub flags4: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PfVal {
    pub q: u8,
    pub n: u32,
    pub q_skip: u8,
    pub mode_v: u8,
    pub mode_n: u32,
    pub has_extra: bool,
}

#[derive(Debug, Clone)]
pub struct PredFloors {
    pub arch: Arch,
    pub sha256: [u8; 32],
    pub strings: Vec<String>,
    pub str_to_id: AHashMap<String, u32>,
    pub predq: AHashMap<PfPred13Key, PfVal>,
    pub cellq: AHashMap<PfKey13, PfVal>,
    pub pred11q: AHashMap<PfPred11Key, PfVal>,
    pub cell11q: AHashMap<PfKey11, PfVal>,
    pub midq: AHashMap<PfKey9, PfVal>,
    pub coarseq: AHashMap<PfCoarseKey, PfVal>,
    pub winmidq: AHashMap<PfKey9, PfVal>,
    pub wincoarseq: AHashMap<PfCoarseKey, PfVal>,
}

impl Default for PredFloors {
    fn default() -> Self {
        Self {
            arch: Arch::Sm100a,
            sha256: [0u8; 32],
            strings: Vec::new(),
            str_to_id: AHashMap::new(),
            predq: AHashMap::new(),
            cellq: AHashMap::new(),
            pred11q: AHashMap::new(),
            cell11q: AHashMap::new(),
            midq: AHashMap::new(),
            coarseq: AHashMap::new(),
            winmidq: AHashMap::new(),
            wincoarseq: AHashMap::new(),
        }
    }
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

struct Sha256 {
    state: [u32; 8],
    len: u64,
    buf: [u8; 64],
    pos: usize,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            len: 0,
            buf: [0; 64],
            pos: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        let next = [a, b, c, d, e, f, g, h];
        for (s, n) in self.state.iter_mut().zip(next) {
            *s = s.wrapping_add(n);
        }
    }

    fn update(&mut self, data: &[u8]) {
        self.len = self.len.wrapping_add(data.len() as u64);
        let mut off = 0;
        while off < data.len() {
            let take = (64 - self.pos).min(data.len() - off);
            self.buf[self.pos..self.pos + take].copy_from_slice(&data[off..off + take]);
            self.pos += take;
            off += take;
            if self.pos == 64 {
                let block = self.buf;
                self.compress(&block);
                self.pos = 0;
            }
        }
    }

    fn finalize_bytes(mut self) -> [u8; 32] {
        let bit_len = self.len.wrapping_mul(8);
        self.update(&[0x80]);
        while self.pos != 56 {
            self.buf[self.pos] = 0;
            self.pos += 1;
            if self.pos == 64 {
                let block = self.buf;
                self.compress(&block);
                self.pos = 0;
            }
        }
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);
        let mut out = [0u8; 32];
        for (i, word) in self.state.into_iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

pub(super) fn sha256(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize_bytes()
}

struct Sha256Reader<R: Read> {
    inner: R,
    hasher: Sha256,
    bytes_read: u64,
    hash_enabled: bool,
}

impl<R: Read> Sha256Reader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
            bytes_read: 0,
            hash_enabled: true,
        }
    }
}

impl<R: Read> Read for Sha256Reader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n > 0 {
            self.bytes_read = self.bytes_read.saturating_add(n as u64);
            if self.hash_enabled {
                self.hasher.update(&buf[..n]);
            }
        }
        Ok(n)
    }
}

const CAP_ALLOC_HINT: usize = 65_536;

#[inline]
fn checked_count(
    count: u32,
    min_entry_bytes: u64,
    remaining: u64,
    label: &str,
) -> Result<usize, String> {
    let need = u64::from(count).checked_mul(min_entry_bytes);
    if need.is_none_or(|n| n > remaining) {
        return Err(format!(
            "pred_floors {label} count {count} (min {min_entry_bytes}B each) exceeds {remaining} remaining bytes"
        ));
    }
    Ok(count as usize)
}

#[inline]
fn decode_hex_sha256(hex: &str) -> Result<[u8; 32], String> {
    let bytes = hex.as_bytes();
    if bytes.len() != 64 {
        return Err(format!("invalid pred_floors sha256 hex length {}", bytes.len()));
    }
    let hex_val = |b: u8| -> Result<u8, String> {
        match b {
            b'0'..=b'9' => Ok(b - b'0'),
            b'a'..=b'f' => Ok(b - b'a' + 10),
            b'A'..=b'F' => Ok(b - b'A' + 10),
            _ => Err(format!("invalid hex char in pred_floors sha256: {b}")),
        }
    };
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = (hex_val(bytes[2 * i])? << 4) | hex_val(bytes[2 * i + 1])?;
    }
    Ok(out)
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(b[0])
}

fn read_u16<R: Read>(r: &mut R) -> Result<u16, String> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}

fn read_val<R: Read>(r: &mut R) -> Result<PfVal, String> {
    let tag = read_u8(r)?;
    let q = read_u8(r)?;
    let n = read_u32(r)?;
    if tag == 1 {
        let q_skip = read_u8(r)?;
        let mode_v = read_u8(r)?;
        let mode_n = read_u32(r)?;
        Ok(PfVal {
            q,
            n,
            q_skip,
            mode_v,
            mode_n,
            has_extra: true,
        })
    } else if tag == 0 {
        Ok(PfVal {
            q,
            n,
            q_skip: 0,
            mode_v: 0,
            mode_n: 0,
            has_extra: false,
        })
    } else {
        Err(format!("invalid pred_floors value tag {tag}"))
    }
}

impl PredFloors {
    pub fn load(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        Self::load_from_file(f, path)
    }

    pub fn load_from_file(f: File, path: &Path) -> Result<Self, String> {
        let file_len = f
            .metadata()
            .map_err(|e| format!("stat {}: {e}", path.display()))?
            .len();
        let mut r = Sha256Reader::new(BufReader::with_capacity(256 * 1024, f));
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != PFBIN_MAGIC {
            return Err(format!("bad pred_floors magic in {}", path.display()));
        }
        let arch_len = read_u16(&mut r)? as usize;
        if arch_len == 0 || arch_len > 64 {
            return Err(format!("invalid pred_floors arch header length {arch_len} in {}", path.display()));
        }
        let mut arch_bytes = vec![0u8; arch_len];
        r.read_exact(&mut arch_bytes).map_err(|e| e.to_string())?;
        let arch_str = std::str::from_utf8(&arch_bytes)
            .map_err(|e| format!("invalid pred_floors arch utf8 in {}: {e}", path.display()))?;
        let arch = Arch::parse(arch_str)
            .map_err(|e| format!("unknown pred_floors arch {arch_str:?} in {}: {e}", path.display()))?;

        let mut header_digest = [0u8; 32];
        r.hash_enabled = false;
        r.read_exact(&mut header_digest).map_err(|e| e.to_string())?;
        r.hash_enabled = true;

        let n_strings_u32 = read_u32(&mut r)?;
        let n_strings = checked_count(
            n_strings_u32,
            2,
            file_len.saturating_sub(r.bytes_read),
            "strings",
        )?;
        let mut strings = Vec::with_capacity(n_strings.min(CAP_ALLOC_HINT));
        let mut str_to_id = AHashMap::with_capacity(n_strings.min(CAP_ALLOC_HINT));
        for idx in 0..n_strings {
            let slen = read_u16(&mut r)? as usize;
            let rem = file_len.saturating_sub(r.bytes_read);
            if (slen as u64) > rem {
                return Err(format!(
                    "pred_floors string length {slen} exceeds {rem} remaining bytes"
                ));
            }
            let mut buf = vec![0u8; slen];
            r.read_exact(&mut buf).map_err(|e| e.to_string())?;
            let s = String::from_utf8(buf).map_err(|e| e.to_string())?;
            str_to_id.insert(s.clone(), idx as u32);
            strings.push(s);
        }
        let chk = |id: u32| -> Result<u32, String> {
            if (id as usize) < n_strings {
                Ok(id)
            } else {
                Err(format!("string id {id} out of bounds ({n_strings})"))
            }
        };

        let n_predq = checked_count(
            read_u32(&mut r)?,
            29,
            file_len.saturating_sub(r.bytes_read),
            "predq",
        )?;
        let mut predq = AHashMap::with_capacity(n_predq.min(CAP_ALLOC_HINT));
        for _ in 0..n_predq {
            let key = PfKey13 {
                fsig_id: chk(read_u32(&mut r)?)?,
                next_id: chk(read_u32(&mut r)?)?,
                prev_id: chk(read_u32(&mut r)?)?,
                next2_id: chk(read_u32(&mut r)?)?,
                prev2_id: chk(read_u32(&mut r)?)?,
                flags: read_u16(&mut r)?,
            };
            let pred = read_u8(&mut r)?;
            let val = read_val(&mut r)?;
            predq.insert(PfPred13Key { key, pred }, val);
        }

        let n_cellq = checked_count(
            read_u32(&mut r)?,
            28,
            file_len.saturating_sub(r.bytes_read),
            "cellq",
        )?;
        let mut cellq = AHashMap::with_capacity(n_cellq.min(CAP_ALLOC_HINT));
        for _ in 0..n_cellq {
            let key = PfKey13 {
                fsig_id: chk(read_u32(&mut r)?)?,
                next_id: chk(read_u32(&mut r)?)?,
                prev_id: chk(read_u32(&mut r)?)?,
                next2_id: chk(read_u32(&mut r)?)?,
                prev2_id: chk(read_u32(&mut r)?)?,
                flags: read_u16(&mut r)?,
            };
            let val = read_val(&mut r)?;
            cellq.insert(key, val);
        }

        let n_pred11q = checked_count(
            read_u32(&mut r)?,
            28,
            file_len.saturating_sub(r.bytes_read),
            "pred11q",
        )?;
        let mut pred11q = AHashMap::with_capacity(n_pred11q.min(CAP_ALLOC_HINT));
        for _ in 0..n_pred11q {
            let key = PfKey11 {
                fsig_id: chk(read_u32(&mut r)?)?,
                next_id: chk(read_u32(&mut r)?)?,
                prev_id: chk(read_u32(&mut r)?)?,
                next2_id: chk(read_u32(&mut r)?)?,
                prev2_id: chk(read_u32(&mut r)?)?,
                flags5: read_u8(&mut r)?,
            };
            let pred = read_u8(&mut r)?;
            let val = read_val(&mut r)?;
            pred11q.insert(PfPred11Key { key, pred }, val);
        }

        let n_cell11q = checked_count(
            read_u32(&mut r)?,
            27,
            file_len.saturating_sub(r.bytes_read),
            "cell11q",
        )?;
        let mut cell11q = AHashMap::with_capacity(n_cell11q.min(CAP_ALLOC_HINT));
        for _ in 0..n_cell11q {
            let key = PfKey11 {
                fsig_id: chk(read_u32(&mut r)?)?,
                next_id: chk(read_u32(&mut r)?)?,
                prev_id: chk(read_u32(&mut r)?)?,
                next2_id: chk(read_u32(&mut r)?)?,
                prev2_id: chk(read_u32(&mut r)?)?,
                flags5: read_u8(&mut r)?,
            };
            let val = read_val(&mut r)?;
            cell11q.insert(key, val);
        }

        let n_midq = checked_count(
            read_u32(&mut r)?,
            19,
            file_len.saturating_sub(r.bytes_read),
            "midq",
        )?;
        let mut midq = AHashMap::with_capacity(n_midq.min(CAP_ALLOC_HINT));
        for _ in 0..n_midq {
            let key = PfKey9 {
                fsig_id: chk(read_u32(&mut r)?)?,
                next_id: chk(read_u32(&mut r)?)?,
                prev_id: chk(read_u32(&mut r)?)?,
                flags5: read_u8(&mut r)?,
            };
            let val = read_val(&mut r)?;
            midq.insert(key, val);
        }

        let n_coarseq = checked_count(
            read_u32(&mut r)?,
            15,
            file_len.saturating_sub(r.bytes_read),
            "coarseq",
        )?;
        let mut coarseq = AHashMap::with_capacity(n_coarseq.min(CAP_ALLOC_HINT));
        for _ in 0..n_coarseq {
            let key = PfCoarseKey {
                root_id: chk(read_u32(&mut r)?)?,
                next_id: chk(read_u32(&mut r)?)?,
                flags4: read_u8(&mut r)?,
            };
            let val = read_val(&mut r)?;
            coarseq.insert(key, val);
        }

        let n_winmidq = checked_count(
            read_u32(&mut r)?,
            19,
            file_len.saturating_sub(r.bytes_read),
            "winmidq",
        )?;
        let mut winmidq = AHashMap::with_capacity(n_winmidq.min(CAP_ALLOC_HINT));
        for _ in 0..n_winmidq {
            let key = PfKey9 {
                fsig_id: chk(read_u32(&mut r)?)?,
                next_id: chk(read_u32(&mut r)?)?,
                prev_id: chk(read_u32(&mut r)?)?,
                flags5: read_u8(&mut r)?,
            };
            let val = read_val(&mut r)?;
            winmidq.insert(key, val);
        }

        let n_wincoarseq = checked_count(
            read_u32(&mut r)?,
            15,
            file_len.saturating_sub(r.bytes_read),
            "wincoarseq",
        )?;
        let mut wincoarseq = AHashMap::with_capacity(n_wincoarseq.min(CAP_ALLOC_HINT));
        for _ in 0..n_wincoarseq {
            let key = PfCoarseKey {
                root_id: chk(read_u32(&mut r)?)?,
                next_id: chk(read_u32(&mut r)?)?,
                flags4: read_u8(&mut r)?,
            };
            let val = read_val(&mut r)?;
            wincoarseq.insert(key, val);
        }

        if r.bytes_read != file_len {
            return Err(format!(
                "pred_floors trailing bytes in {}: read {} of {} bytes",
                path.display(),
                r.bytes_read,
                file_len
            ));
        }
        let mut probe = [0u8; 1];
        if r.read(&mut probe).map_err(|e| e.to_string())? != 0 {
            return Err(format!("pred_floors trailing bytes past EOF in {}", path.display()));
        }
        let computed_digest = r.hasher.finalize_bytes();
        if computed_digest != header_digest {
            return Err(format!(
                "pred_floors digest mismatch in {}",
                path.display()
            ));
        }

        Ok(Self {
            arch,
            sha256: computed_digest,
            strings,
            str_to_id,
            predq,
            cellq,
            pred11q,
            cell11q,
            midq,
            coarseq,
            winmidq,
            wincoarseq,
        })
    }

    pub fn load_verified(
        path: &Path,
        expected_arch: Arch,
        expected_sha256: Option<&str>,
    ) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        Self::load_verified_file(f, path, expected_arch, expected_sha256)
    }

    pub fn load_verified_file(
        f: File,
        path: &Path,
        expected_arch: Arch,
        expected_sha256: Option<&str>,
    ) -> Result<Self, String> {
        let pf = Self::load_from_file(f, path)?;
        if pf.arch != expected_arch {
            return Err(format!(
                "pred_floors architecture mismatch in {}: expected {}, found {}",
                path.display(),
                expected_arch.as_str(),
                pf.arch.as_str()
            ));
        }
        if let Some(hex) = expected_sha256 {
            let want = decode_hex_sha256(hex)?;
            if pf.sha256 != want {
                return Err(format!(
                    "pred_floors sha256 mismatch in {}: header digest does not match expected",
                    path.display()
                ));
            }
        }
        Ok(pf)
    }

    #[inline]
    pub fn id_of(&self, s: &str) -> Option<u32> {
        self.str_to_id.get(s).copied()
    }

    /// True when none of the eight Layer-1 quantile tables contain any entry.
    pub fn is_empty(&self) -> bool {
        self.predq.is_empty()
            && self.cellq.is_empty()
            && self.pred11q.is_empty()
            && self.cell11q.is_empty()
            && self.midq.is_empty()
            && self.coarseq.is_empty()
            && self.winmidq.is_empty()
            && self.wincoarseq.is_empty()
    }
}

#[cfg(test)]
pub(crate) fn test_encode_minimal_pfbin002(arch: &str) -> (Vec<u8>, String) {
    let mut payload = Vec::new();
    // 2 strings: "BEG", "END"
    payload.extend_from_slice(&2u32.to_le_bytes());
    for s in ["BEG", "END"] {
        payload.extend_from_slice(&(s.len() as u16).to_le_bytes());
        payload.extend_from_slice(s.as_bytes());
    }
    // 8 empty map counts
    for _ in 0..8 {
        payload.extend_from_slice(&0u32.to_le_bytes());
    }
    let arch_b = arch.as_bytes();
    let mut prefix = Vec::with_capacity(10 + arch_b.len());
    prefix.extend_from_slice(PFBIN_MAGIC);
    prefix.extend_from_slice(&(arch_b.len() as u16).to_le_bytes());
    prefix.extend_from_slice(arch_b);

    let mut hasher = Sha256::new();
    hasher.update(&prefix);
    hasher.update(&payload);
    let digest = hasher.finalize_bytes();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(hex, "{b:02x}");
    }
    let mut out = prefix;
    out.extend_from_slice(&digest);
    out.extend_from_slice(&payload);
    (out, hex)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pfbin002_integrity_arch_eof_and_oom_bounds() {
        let dir = std::env::temp_dir().join(format!("sass_tdb_pf002_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let (valid, hex) = test_encode_minimal_pfbin002("sm_100a");
        let p_ok = dir.join("valid.pfbin");
        std::fs::write(&p_ok, &valid).unwrap();
        let mut pf = PredFloors::load_verified(&p_ok, Arch::Sm100a, Some(&hex)).unwrap();
        assert_eq!(pf.arch, Arch::Sm100a);
        assert_eq!(pf.strings, vec!["BEG", "END"]);
        assert!(pf.is_empty());
        pf.coarseq.insert(PfCoarseKey { root_id: 0, next_id: 0, flags4: 0 }, PfVal::default());
        assert!(!pf.is_empty());

        // Wrong arch refuses.
        assert!(PredFloors::load_verified(&p_ok, Arch::Sm90a, Some(&hex)).is_err());

        // Flipped payload byte refuses.
        let mut flipped = valid.clone();
        let last = flipped.len() - 1;
        flipped[last] ^= 0x01;
        let p_flip = dir.join("flip.pfbin");
        std::fs::write(&p_flip, &flipped).unwrap();
        assert!(PredFloors::load(&p_flip).is_err());

        // Trailing extra byte refuses.
        let mut trailing = valid.clone();
        trailing.push(0);
        let p_trail = dir.join("trail.pfbin");
        std::fs::write(&p_trail, &trailing).unwrap();
        assert!(PredFloors::load(&p_trail).is_err());

        // Old PFBIN001 magic refuses.
        let mut old_magic = valid.clone();
        old_magic[..8].copy_from_slice(b"PFBIN001");
        let p_old = dir.join("old.pfbin");
        std::fs::write(&p_old, &old_magic).unwrap();
        assert!(PredFloors::load(&p_old).is_err());

        // Item 26a: absurd n_strings = 0xFFFF_FFFF returns Err cleanly without OOM abort.
        let arch_b = b"sm_100a";
        let mut oom_strings = Vec::new();
        oom_strings.extend_from_slice(PFBIN_MAGIC);
        oom_strings.extend_from_slice(&(arch_b.len() as u16).to_le_bytes());
        oom_strings.extend_from_slice(arch_b);
        oom_strings.extend_from_slice(&[0u8; 32]);
        oom_strings.extend_from_slice(&u32::MAX.to_le_bytes());
        let p_oom1 = dir.join("oom_str.pfbin");
        std::fs::write(&p_oom1, &oom_strings).unwrap();
        assert!(PredFloors::load(&p_oom1).is_err());

        // Item 26a: n_strings = 0, n_predq = 0xFFFF_FFFF returns Err cleanly without OOM abort.
        let mut oom_predq = Vec::new();
        oom_predq.extend_from_slice(PFBIN_MAGIC);
        oom_predq.extend_from_slice(&(arch_b.len() as u16).to_le_bytes());
        oom_predq.extend_from_slice(arch_b);
        oom_predq.extend_from_slice(&[0u8; 32]);
        oom_predq.extend_from_slice(&0u32.to_le_bytes());
        oom_predq.extend_from_slice(&u32::MAX.to_le_bytes());
        let p_oom2 = dir.join("oom_predq.pfbin");
        std::fs::write(&p_oom2, &oom_predq).unwrap();
        assert!(PredFloors::load(&p_oom2).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
