// Copyright 2026 Aroun Demeure
//
// Licensed under the Apache License, Version 2.0 (the "License").

//! The decompression of a compressed fatbin member, which `sassforge/sassforge/materialize/extract.py`
//! otherwise leaves to `cuobjdump --extract-elf` (its `_decoded_extraction` is the caller).
//!
//! A fatbin entry whose flags carry 0x2000 holds an LZ4 block (a token, literals, a 2-byte back
//! offset, lengths extended by 255-runs), and one whose flags carry 0x8000 (CUDA 12.8 and later)
//! holds zstd frames; either decodes to the entry's declared uncompressed size. Both decoders write
//! into a buffer the caller allocated at the declared size, so the input never sizes an allocation
//! here. A stream that does not decode to exactly that size, or that its decoder rejects, is
//! Outside: what cuobjdump does with it is not ported, so the caller leaves the container to
//! cuobjdump. So is a stream that a reference decoder refuses even where these decoders could read
//! it: an LZ4 block that breaks the end-of-block rules of lz4.c's `LZ4_decompress_safe`, and zstd
//! input holding a skippable frame or a window past the streaming decoder's default limit.
//!
//! The LZ4 decoder is the one of `cudaparsers/src/fatbin.rs` (`decompress_lz4_variant`) with those
//! end-of-block rules added, so the decoder now exists twice and the two copies change together by
//! hand. The zstd one is the C library's single-shot `ZSTD_decompressDCtx`, which reads the frames
//! that file's streaming decoder reads.

use crate::{u16_at, u32_at, u64_at, Fail};

const ZSTD_MAGIC: u32 = 0xFD2F_B528;
/// ZSTD_WINDOWLOG_LIMIT_DEFAULT (27): the window a streaming decoder accepts by default, as the
/// parent crate's does. The single-shot decoder has no such limit, so the port applies it.
const ZSTD_WINDOW_MAX: u64 = 1 << 27;

/// Decode the zstd frames `src` into all of `dst`, or Outside. The decoding context, whose size is
/// fixed and does not depend on the input, is the one allocation, and the C library's
/// `ZSTD_createDCtx` returns null when it fails, which is OutOfMemory here. `ZSTD_decompressDCtx`
/// into a flat buffer allocates nothing more, and any error it reports (a corrupt or cut-short
/// frame, more output than `dst` holds, bytes after the last frame) is Outside. Legacy (pre-1.0)
/// frames are not built in, so they are Outside too.
pub fn zstd_block(src: &[u8], dst: &mut [u8]) -> Result<(), Fail> {
    zstd_frames_within_limits(src)?;
    let mut context = zstd::zstd_safe::DCtx::try_create().ok_or(Fail::OutOfMemory)?;
    match context.decompress(dst, src) {
        Ok(n) if n == dst.len() => Ok(()),
        _ => Err(Fail::Outside),
    }
}

/// Outside unless every frame of `src` is a zstd frame (a skippable frame is Outside) whose window
/// is within ZSTD_WINDOW_MAX: the window descriptor's size, or a single-segment frame's content size
/// (RFC 8878, 3.1.1.1).
fn zstd_frames_within_limits(mut src: &[u8]) -> Result<(), Fail> {
    while !src.is_empty() {
        let fhd = *src.get(4).ok_or(Fail::Outside)?;
        if u32_at(src, 0) != Some(ZSTD_MAGIC) {
            return Err(Fail::Outside);
        }
        let window = if fhd & 0x20 != 0 {
            let at = 5 + [0, 1, 2, 4][(fhd & 3) as usize];
            match fhd >> 6 {
                0 => src.get(at).map(|&b| b as u64),
                1 => u16_at(src, at).map(|v| v as u64 + 256),
                2 => u32_at(src, at).map(|v| v as u64),
                _ => u64_at(src, at),
            }
            .ok_or(Fail::Outside)?
        } else {
            let wd = *src.get(5).ok_or(Fail::Outside)?;
            let base = 1u64 << (10 + (wd >> 3));
            base + base / 8 * (wd & 7) as u64
        };
        if window > ZSTD_WINDOW_MAX {
            return Err(Fail::Outside);
        }
        let n = zstd::zstd_safe::find_frame_compressed_size(src).map_err(|_| Fail::Outside)?;
        src = src.get(n..).filter(|_| n > 0).ok_or(Fail::Outside)?;
    }
    Ok(())
}

/// LZ4's MFLIMIT and LASTLITERALS: a block's last match starts at least 12 bytes before the end of
/// the output, and its last 5 bytes are literals.
const MFLIMIT: usize = 12;
const LASTLITERALS: usize = 5;

/// Decode `src` into all of `dst`, or Outside, with the end-of-block rules of `LZ4_decompress_safe`:
/// a literal run that ends within MFLIMIT of the output's end, or within 8 bytes of the input's end,
/// must end the block, so a block that ends with a match is Outside; and a match must end at least
/// LASTLITERALS bytes before the output's end.
pub fn lz4_block(src: &[u8], dst: &mut [u8]) -> Result<(), Fail> {
    let (n, cap) = (src.len(), dst.len());
    let (mut ip, mut op) = (0usize, 0usize);
    // a length: the nibble, and while it is 15, bytes added up to and including the first not 255
    let length = |nibble: u8, ip: &mut usize| -> Result<usize, Fail> {
        let mut len = nibble as usize;
        if nibble == 15 {
            loop {
                let b = *src.get(*ip).ok_or(Fail::Outside)?;
                *ip += 1;
                len = len.checked_add(b as usize).ok_or(Fail::Outside)?;
                if b != 255 {
                    break;
                }
            }
        }
        Ok(len)
    };
    while ip < n {
        let token = src[ip];
        ip += 1;
        let lit = length(token >> 4, &mut ip)?;
        let lit_end = ip.checked_add(lit).filter(|&e| e <= n).ok_or(Fail::Outside)?;
        let out_end = op.checked_add(lit).filter(|&e| e <= cap).ok_or(Fail::Outside)?;
        dst[op..out_end].copy_from_slice(&src[ip..lit_end]);
        (ip, op) = (lit_end, out_end);
        if ip == n {
            break; // the last sequence has literals only
        }
        if op + MFLIMIT > cap || ip + 8 > n {
            return Err(Fail::Outside); // only the block's last literals may come this close to an end
        }
        let back = src.get(ip..ip + 2).ok_or(Fail::Outside)?;
        let back = u16::from_le_bytes([back[0], back[1]]) as usize;
        ip += 2;
        if back == 0 || back > op {
            return Err(Fail::Outside);
        }
        let len = length(token & 15, &mut ip)?.checked_add(4).ok_or(Fail::Outside)?;
        let out_end = op.checked_add(len).filter(|&e| e <= cap.saturating_sub(LASTLITERALS)).ok_or(Fail::Outside)?;
        // byte by byte, because a match may overlap the bytes it is copying
        for i in op..out_end {
            dst[i] = dst[i - back];
        }
        op = out_end;
    }
    if op != cap {
        return Err(Fail::Outside);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(src: &[u8], size: usize) -> Result<Vec<u8>, Fail> {
        let mut out = vec![0u8; size];
        lz4_block(src, &mut out).map(|_| out)
    }

    #[test]
    fn literals_then_an_overlapping_match() {
        // token 0x31: three literals "abc", a match of 1 + 4 at back offset 3, then seven final literals
        let src = [0x31, b'a', b'b', b'c', 3, 0, 0x70, b'd', b'e', b'f', b'g', b'h', b'i', b'j'];
        assert_eq!(decode(&src, 15).unwrap(), b"abcabcabdefghij");
        // a match at back offset 1 repeats one byte, then eight final literals
        let src = [0x10, b'x', 1, 0, 0x80, b'y', b'y', b'y', b'y', b'y', b'y', b'y', b'y'];
        assert_eq!(decode(&src, 13).unwrap(), b"xxxxxyyyyyyyy");
    }

    #[test]
    fn a_block_that_breaks_the_reference_end_of_block_rules_is_outside() {
        // ends with a match (LZ4_decompress_safe refuses it, although the bytes would decode)
        assert_eq!(decode(&[0x31, b'a', b'b', b'c', 3, 0], 8), Err(Fail::Outside));
        assert_eq!(decode(&[0x10, b'x', 1, 0, 0x10, b'y'], 6), Err(Fail::Outside));
        // a match of 15 + 0 + 4 that ends within the last 5 bytes of the output, then four literals
        let src = [0x3f, b'a', b'b', b'c', 3, 0, 0, 0x40, b'd', b'e', b'f', b'g'];
        assert_eq!(decode(&src, 26), Err(Fail::Outside));
        // literals that end within 12 bytes of the output's end, but a match follows
        let mut src = vec![0x31, b'a', b'b', b'c', 3, 0, 0x50];
        src.extend(b"defgh");
        assert_eq!(decode(&src, 13), Err(Fail::Outside));
    }

    #[test]
    fn a_long_literal_run_uses_its_255_extension() {
        let mut src = vec![0xf0, 255, 2];
        src.extend(std::iter::repeat(b'z').take(15 + 255 + 2));
        assert_eq!(decode(&src, 272).unwrap(), vec![b'z'; 272]);
    }

    #[test]
    fn a_stream_that_does_not_fill_the_declared_size_exactly_is_outside() {
        assert_eq!(decode(&[0x30, b'a', b'b', b'c'], 4), Err(Fail::Outside)); // short
        assert_eq!(decode(&[0x30, b'a', b'b', b'c'], 2), Err(Fail::Outside)); // long
        // one literal, a match, then eight final literals: inputs that pass the end-of-block rules,
        // so they reach the offset check that keeps dst[i - back] from underflowing
        let with_offset = |back: u8| {
            let mut src = vec![0x10, b'a', back, 0, 0x80];
            src.extend(b"zzzzzzzz");
            src
        };
        assert_eq!(decode(&with_offset(1), 13).unwrap(), b"aaaaazzzzzzzz");
        assert_eq!(decode(&with_offset(2), 13), Err(Fail::Outside)); // offset past the output
        assert_eq!(decode(&with_offset(0), 13), Err(Fail::Outside)); // offset 0
        assert_eq!(decode(&[0xf0], 6), Err(Fail::Outside)); // cut length
        assert_eq!(decode(&[0x50, b'a'], 6), Err(Fail::Outside)); // cut literals
    }

    fn unzstd(src: &[u8], size: usize) -> Result<Vec<u8>, Fail> {
        let mut out = vec![0u8; size];
        zstd_block(src, &mut out).map(|_| out)
    }

    #[test]
    fn a_zstd_frame_decodes_to_its_declared_size() {
        let data: Vec<u8> = (0..20_000u32).map(|i| (i % 251) as u8 ^ (i / 997) as u8).collect();
        let frame = zstd::bulk::compress(&data, 19).unwrap();
        assert_eq!(unzstd(&frame, data.len()).unwrap(), data);
        // two frames back to back decode as one stream, as the streaming decoder reads them
        let mut two = frame.clone();
        two.extend(zstd::bulk::compress(b"tail", 3).unwrap());
        let mut want = data.clone();
        want.extend(b"tail");
        assert_eq!(unzstd(&two, want.len()).unwrap(), want);
    }

    #[test]
    fn a_zstd_window_past_the_streaming_limit_is_outside() {
        // the magic, no flags, a window descriptor, then one raw last block "abc"
        let frame = |wd: u8| vec![0x28, 0xb5, 0x2f, 0xfd, 0x00, wd, 0x19, 0, 0, b'a', b'b', b'c'];
        assert_eq!(unzstd(&frame(17 << 3), 3).unwrap(), b"abc"); // 128 MiB, the limit
        assert_eq!(unzstd(&frame(17 << 3 | 1), 3), Err(Fail::Outside)); // 144 MiB
        assert_eq!(unzstd(&frame(18 << 3), 3), Err(Fail::Outside)); // 256 MiB
    }

    #[test]
    fn a_zstd_stream_that_does_not_decode_to_exactly_its_size_is_outside() {
        let data = vec![7u8; 5000];
        let frame = zstd::bulk::compress(&data, 3).unwrap();
        assert_eq!(unzstd(&frame, 4999), Err(Fail::Outside)); // more output than the buffer
        assert_eq!(unzstd(&frame, 5001), Err(Fail::Outside)); // short of the size
        assert_eq!(unzstd(&frame[..frame.len() - 1], 5000), Err(Fail::Outside)); // cut short
        assert_eq!(unzstd(&[], 5000), Err(Fail::Outside)); // nothing
        assert_eq!(unzstd(b"not zstd at all", 5000), Err(Fail::Outside)); // no magic
        let mut trailing = frame.clone();
        trailing.extend(b"junk");
        assert_eq!(unzstd(&trailing, 5000), Err(Fail::Outside)); // bytes after the frame
        let mut skippable = vec![0x50, 0x2a, 0x4d, 0x18, 1, 0, 0, 0, 0xaa];
        skippable.extend(&frame);
        assert_eq!(unzstd(&skippable, 5000), Err(Fail::Outside)); // a skippable frame
        // every single-bit flip either still decodes to the size (a flip zstd cannot see) or is Outside
        for bit in 0..frame.len() * 8 {
            let mut flipped = frame.clone();
            flipped[bit / 8] ^= 1 << (bit % 8);
            match unzstd(&flipped, 5000) {
                Ok(out) => assert_eq!(out.len(), 5000),
                Err(fail) => assert_eq!(fail, Fail::Outside),
            }
        }
    }
}
