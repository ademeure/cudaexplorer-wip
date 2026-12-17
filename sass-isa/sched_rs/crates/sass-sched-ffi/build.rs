//! Emit a deterministic SHA-256 build stamp (`SASS_SCHED_RS_BUILD_STAMP`) over all
//! workspace sources and `semantics.json` so `sass-isa/tools/stall/sched_rs_bridge.py`, whose
//! `workspace_stamp` ports `collect_workspace_inputs` below, detects any stale binary (`#5808 Boundary V14`).

use std::fs;
use std::path::{Path, PathBuf};

const K: [u32; 64] = [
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
                .wrapping_add(K[i])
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

    fn finalize_hex(mut self) -> String {
        let bit_len = self.len.wrapping_mul(8);
        self.update(&[0x80]);
        while self.pos != 56 {
            if self.pos == 0 && self.len > 0 {
                // wait until self.pos reaches 56 via zero bytes
            }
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
        let mut hex = String::with_capacity(64);
        for word in self.state {
            use std::fmt::Write;
            let _ = write!(hex, "{word:08x}");
        }
        hex
    }
}

fn collect_rs_recursive(dir: &Path, dirs: &mut Vec<PathBuf>, out: &mut Vec<PathBuf>) {
    dirs.push(dir.to_path_buf());
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                collect_rs_recursive(&p, dirs, out);
            } else if p.extension().is_some_and(|e| e == "rs") {
                out.push(p);
            }
        }
    }
}

fn collect_workspace_inputs(ws_root: &Path) -> (Vec<PathBuf>, Vec<PathBuf>) {
    let mut dirs = Vec::new();
    let mut files = Vec::new();
    // Not the workspace root itself: Cargo scans a watched folder whole, and the root holds `target/`, which every
    // build writes, so the library would be rebuilt on every call. Its two files are watched by name instead.
    for top in ["Cargo.toml", "Cargo.lock"] {
        let p = ws_root.join(top);
        if p.is_file() {
            files.push(p);
        }
    }
    let crates_dir = ws_root.join("crates");
    if crates_dir.is_dir() {
        dirs.push(crates_dir.clone());
    }
    if let Ok(entries) = fs::read_dir(&crates_dir) {
        for entry in entries.flatten() {
            let cdir = entry.path();
            if !cdir.is_dir() {
                continue;
            }
            dirs.push(cdir.clone());
            for f in ["Cargo.toml", "build.rs", "semantics.json"] {
                let p = cdir.join(f);
                if p.is_file() {
                    files.push(p);
                }
            }
            let src = cdir.join("src");
            if src.is_dir() {
                collect_rs_recursive(&src, &mut dirs, &mut files);
            }
        }
    }
    dirs.sort();
    dirs.dedup();
    files.sort_by(|a, b| {
        let ra = a.strip_prefix(ws_root).unwrap_or(a).to_string_lossy().replace('\\', "/");
        let rb = b.strip_prefix(ws_root).unwrap_or(b).to_string_lossy().replace('\\', "/");
        ra.cmp(&rb)
    });
    files.dedup();
    (dirs, files)
}

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let ws_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("sass-sched-ffi must sit under <ws>/crates/sass-sched-ffi")
        .to_path_buf();

    let (dirs, files) = collect_workspace_inputs(&ws_root);
    for dir in &dirs {
        println!("cargo:rerun-if-changed={}", dir.display());
    }
    let mut hasher = Sha256::new();
    for path in &files {
        println!("cargo:rerun-if-changed={}", path.display());
        let rel = path
            .strip_prefix(&ws_root)
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/");
        hasher.update(rel.as_bytes());
        hasher.update(&[0u8]);
        let bytes = fs::read(path).expect("read workspace source for build stamp");
        hasher.update(&bytes);
        hasher.update(&[0u8]);
    }
    let stamp = hasher.finalize_hex();
    println!("cargo:rustc-env=SASS_SCHED_RS_BUILD_STAMP={stamp}");
}
