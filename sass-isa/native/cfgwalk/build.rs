//! Compute a deterministic SHA-256 over all `src/**/*.rs` files and expose
//! `NATIVE_SRC_HASH` at compile time without emitting `rerun-if-env-changed`.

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
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([block[4 * i], block[4 * i + 1], block[4 * i + 2], block[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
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
        for (s, v) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *s = s.wrapping_add(v);
        }
    }

    fn update(&mut self, data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        let mut idx = 0;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            idx += take;
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while idx + 64 <= data.len() {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[idx..idx + 64]);
            self.compress(&block);
            idx += 64;
        }
        if idx < data.len() {
            let rem = data.len() - idx;
            self.buf[..rem].copy_from_slice(&data[idx..]);
            self.buf_len = rem;
        }
    }

    fn finish_hex(mut self) -> String {
        let bits = self.total_bits;
        self.update(&[0x80]);
        while self.buf_len != 56 {
            self.update(&[0u8]);
        }
        let len_bytes = bits.to_be_bytes();
        self.buf[56..64].copy_from_slice(&len_bytes);
        let block = self.buf;
        self.compress(&block);
        let mut out = String::with_capacity(64);
        for word in self.state {
            for b in word.to_be_bytes() {
                out.push(char::from(b"0123456789abcdef"[(b >> 4) as usize]));
                out.push(char::from(b"0123456789abcdef"[(b & 0xf) as usize]));
            }
        }
        out
    }
}

/// Every `.rs` file below `dir`, as its path from the crate with `/` between the names (`rel` is
/// `dir`'s). The loader's Python twin of this hash walks the same way: a folder is entered, a link to one
/// too, and a name that ends in `.rs` counts when it is a file or a link to one. A link that
/// points nowhere (an editor's lock file, `.#lib.rs`) is no source, and rustc could not read it.
/// `above` holds the folders being walked, resolved: a link that leads back to one of them is
/// not entered, because that walk would end only at the system's limits on links and on the
/// length of a path, which this script's relative paths and Python's absolute ones reach at
/// different depths.
fn collect(dir: &Path, rel: &str, above: &mut Vec<PathBuf>, files: &mut Vec<String>) -> std::io::Result<()> {
    let real = fs::canonicalize(dir)?;
    if above.contains(&real) {
        return Ok(());
    }
    above.push(real);
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        // A name that is not UTF-8 keeps its ending here, so a folder is still entered and a
        // file that is no source is still passed by.
        let raw = entry.file_name();
        let name = raw.to_string_lossy();
        let path = entry.path();
        let rel = format!("{rel}/{name}");
        if path.is_dir() {
            collect(&path, &rel, above, files)?;
        } else if name.ends_with(".rs") && path.is_file() {
            // The hash covers the path as UTF-8, and Python's twin cannot encode this one either.
            if path.to_str().is_none() {
                panic!("the path of a source file is not UTF-8: {path:?}");
            }
            files.push(rel);
        }
    }
    above.pop();
    Ok(())
}

fn main() {
    let mut files = Vec::new();
    if let Err(err) = collect(Path::new("src"), "src", &mut Vec::new(), &mut files) {
        panic!("failed to walk src/: {err}");
    }
    files.sort();
    // Each file is named, so that the binary store (scripts/binstore.py) can see that git tracks
    // every source this script read.
    println!("cargo:rerun-if-changed=build.rs");
    // And the folder, so that cargo reruns this script when a file is added: a new file that no
    // `mod` line names yet changes none of the files listed below, and the library would keep
    // its old hash while Python's includes the file. The binary store keeps no build that watches
    // a folder, so each `make` runs cargo for this library, and cargo builds it when it is not fresh.
    println!("cargo:rerun-if-changed=src");
    let mut hasher = Sha256::new();
    for rel in &files {
        println!("cargo:rerun-if-changed={rel}");
        let bytes = match fs::read(rel) {
            Ok(b) => b,
            Err(err) => panic!("failed to read {rel}: {err}"),
        };
        hasher.update(rel.as_bytes());
        hasher.update(b"\0");
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
        hasher.update(b"\0");
    }
    println!("cargo:rustc-env=NATIVE_SRC_HASH={}", hasher.finish_hex());
}
