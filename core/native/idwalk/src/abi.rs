//! The ABI version, the sources the library is built from, and the wire format's pieces.
//! `core/rsi_core/_idwalk.py` holds the Python side of each.

/// Bumped with every change to an export or to the wire format.
pub const ABI_VERSION: u32 = 5;

/// The crate's sources, in `_idwalk.SOURCES` order: the loader compares each with the file on disk,
/// so a library built from other sources is never used.
pub const SOURCES: [&[u8]; 4] = [
    include_bytes!("lib.rs"),
    include_bytes!("abi.rs"),
    include_bytes!("sha256.rs"),
    include_bytes!("walk.rs"),
];

// How a walk or a realpath ended: its answer, the OSError Python raises there (errno, file name), or
// a chain of links nested deeper than the library resolves, which the glue hands to Python's own
// realpath (or walk), whose recursion limit decides.
pub const ANSWER: u8 = 0;
pub const RAISED: u8 = 1;
pub const RECURSED: u8 = 2;

// A walk entry's kind.
pub const KIND_REG: u8 = 0;
pub const KIND_OTHER: u8 = 1;
pub const KIND_LINK: u8 = 2;
pub const KIND_SAME: u8 = 3;

// How a file's hash ended.
pub const HASH_OK: u8 = 0;
pub const HASH_ERRNO: u8 = 1;
pub const HASH_ERRNO_BARE: u8 = 2;
pub const HASH_NOT_REGULAR: u8 = 3;
pub const HASH_CHANGING: u8 = 4;

/// Reads a little-endian wire buffer.
pub struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    pub fn read_bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        let s = self.buf.get(self.pos..end)?;
        self.pos = end;
        Some(s)
    }

    pub fn read_u32(&mut self) -> Option<u32> {
        let b = self.read_bytes(4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub fn at_end(&self) -> bool {
        self.pos == self.buf.len()
    }
}

pub fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub fn push_i32(out: &mut Vec<u8>, v: i32) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub fn push_i64(out: &mut Vec<u8>, v: i64) {
    out.extend_from_slice(&v.to_le_bytes());
}
