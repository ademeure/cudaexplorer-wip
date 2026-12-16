//! Guard-zone verification (`sasstrace/decode.py:zero_guard` parity).

use crate::abi::GuardResult;

#[inline]
fn fill_byte(fill: &[u8], idx: usize) -> u8 {
    if fill.is_empty() {
        0
    } else {
        fill[idx % fill.len()]
    }
}

#[inline]
fn scan_u64_zero(zone: &[u8]) -> (usize, usize, usize) {
    let g = zone.len();
    let mut diff_bytes: usize = 0;
    let mut first = usize::MAX;
    let mut last: usize = 0;

    let chunks = g / 8;
    let mut i = 0;
    while i < chunks {
        let base = i * 8;
        let w = u64::from_le_bytes([
            zone[base],
            zone[base + 1],
            zone[base + 2],
            zone[base + 3],
            zone[base + 4],
            zone[base + 5],
            zone[base + 6],
            zone[base + 7],
        ]);
        if w != 0 {
            for j in 0..8 {
                if zone[base + j] != 0 {
                    diff_bytes += 1;
                    let idx = base + j;
                    if idx < first {
                        first = idx;
                    }
                    last = idx;
                }
            }
        }
        i += 1;
    }
    let tail = chunks * 8;
    for idx in tail..g {
        if zone[idx] != 0 {
            diff_bytes += 1;
            if idx < first {
                first = idx;
            }
            last = idx;
        }
    }
    (diff_bytes, first, last)
}

#[inline]
fn scan_u64_pattern(zone: &[u8], pat8: u64) -> (usize, usize, usize) {
    let g = zone.len();
    let pat_bytes = pat8.to_le_bytes();
    let mut diff_bytes: usize = 0;
    let mut first = usize::MAX;
    let mut last: usize = 0;

    let chunks = g / 8;
    let mut i = 0;
    while i < chunks {
        let base = i * 8;
        let w = u64::from_le_bytes([
            zone[base],
            zone[base + 1],
            zone[base + 2],
            zone[base + 3],
            zone[base + 4],
            zone[base + 5],
            zone[base + 6],
            zone[base + 7],
        ]);
        let x = w ^ pat8;
        if x != 0 {
            for j in 0..8 {
                if (zone[base + j] ^ pat_bytes[j]) != 0 {
                    diff_bytes += 1;
                    let idx = base + j;
                    if idx < first {
                        first = idx;
                    }
                    last = idx;
                }
            }
        }
        i += 1;
    }
    let tail = chunks * 8;
    for idx in tail..g {
        if (zone[idx] ^ pat_bytes[idx - tail]) != 0 {
            diff_bytes += 1;
            if idx < first {
                first = idx;
            }
            last = idx;
        }
    }
    (diff_bytes, first, last)
}

/// The bytes of `zone` that differ from `fill` repeated from its start (zeros when `fill` is empty):
/// their count, first and last offset, and the first 8 differing 4-byte words with the value read back.
/// When the word scan reaches the last, short word of a guard whose length is no multiple of 4, it stops
/// and sets `short_word`: `_zero_guard_py` (main's code) raises struct.error there, and so does the glue.
pub fn scan_guard(zone: &[u8], fill: &[u8]) -> GuardResult {
    let g = zone.len();
    let mut res = GuardResult {
        intact: 1,
        ..GuardResult::default()
    };
    if g == 0 {
        return res;
    }

    let (diff_bytes, first, last) = if fill.is_empty() {
        scan_u64_zero(zone)
    } else if fill.len() == 1 {
        let pat = u64::from_le_bytes([fill[0]; 8]);
        scan_u64_pattern(zone, pat)
    } else if fill.len() == 2 {
        let pat = u64::from_le_bytes([
            fill[0], fill[1], fill[0], fill[1], fill[0], fill[1], fill[0], fill[1],
        ]);
        scan_u64_pattern(zone, pat)
    } else if fill.len() == 4 {
        let pat = u64::from_le_bytes([
            fill[0], fill[1], fill[2], fill[3], fill[0], fill[1], fill[2], fill[3],
        ]);
        scan_u64_pattern(zone, pat)
    } else if fill.len() == 8 {
        let pat = u64::from_le_bytes([
            fill[0], fill[1], fill[2], fill[3], fill[4], fill[5], fill[6], fill[7],
        ]);
        scan_u64_pattern(zone, pat)
    } else {
        let mut db: usize = 0;
        let mut f = usize::MAX;
        let mut l: usize = 0;
        let flen = fill.len();
        let mut fi = 0usize;
        for (idx, &b) in zone.iter().enumerate() {
            if b != fill[fi] {
                db += 1;
                if idx < f {
                    f = idx;
                }
                l = idx;
            }
            fi += 1;
            if fi == flen {
                fi = 0;
            }
        }
        (db, f, l)
    };

    if diff_bytes == 0 {
        return res;
    }

    res.intact = 0;
    res.diff_bytes = diff_bytes as u64;
    res.first = first as u64;
    res.last = last as u64;

    let mut off = first & !3usize;
    let mut n_words = 0usize;
    while off < g {
        if off + 4 > g {
            res.short_word = 1;
            break;
        }
        let mut differs = 0u8;
        let mut word = [0u8; 4];
        for k in off..off + 4 {
            differs |= zone[k] ^ fill_byte(fill, k);
            word[k - off] = zone[k];
        }
        if differs != 0 {
            res.word_offs[n_words] = off as u64;
            res.word_vals[n_words] = u32::from_le_bytes(word);
            n_words += 1;
            if n_words == 8 {
                break;
            }
        }
        off += 4;
    }
    res.n_words = n_words as u32;
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_and_intact() {
        assert_eq!(scan_guard(&[], &[]).intact, 1);

        let zeros = vec![0u8; 4096];
        assert_eq!(scan_guard(&zeros, &[]).intact, 1);

        let pat = b"\xde\xad\xbe\xef";
        let filled: Vec<u8> = pat.iter().copied().cycle().take(1024).collect();
        assert_eq!(scan_guard(&filled, pat).intact, 1);
    }

    #[test]
    fn a_scan_reaching_the_short_last_word_stops_there() {
        let buf = [0u8, 0, 0, 0, 0, 7];
        let res = scan_guard(&buf, &[]);
        assert_eq!((res.intact, res.diff_bytes, res.first, res.last), (0, 1, 5, 5));
        assert_eq!((res.short_word, res.n_words), (1, 0));
        // eight differing words before the short one end the scan first, as in main
        let mut buf = vec![1u8; 33];
        buf[32] = 0;
        let res = scan_guard(&buf, &[]);
        assert_eq!((res.short_word, res.n_words), (0, 8));
    }

    #[test]
    fn single_and_multi_diff_words() {
        let mut buf = vec![0u8; 128];
        buf[5] = 0x11;
        buf[6] = 0x22;
        buf[99] = 0xff;
        let res = scan_guard(&buf, &[]);
        assert_eq!(res.intact, 0);
        assert_eq!(res.diff_bytes, 3);
        assert_eq!(res.first, 5);
        assert_eq!(res.last, 99);
        assert_eq!(res.n_words, 2);
        assert_eq!(res.word_offs[0], 4);
        assert_eq!(res.word_vals[0], u32::from_le_bytes([0, 0x11, 0x22, 0]));
        assert_eq!(res.word_offs[1], 96);
        assert_eq!(res.word_vals[1], 0xff00_0000);
    }

    #[test]
    fn custom_odd_fill_and_cap_8_words() {
        let fill = b"\x01\x02\x03\x04\x05\x06\x07";
        let mut buf: Vec<u8> = fill.iter().copied().cycle().take(64).collect();
        for w in 0..10 {
            buf[w * 4 + 1] ^= 0x80;
        }
        let res = scan_guard(&buf, fill);
        assert_eq!(res.intact, 0);
        assert_eq!(res.diff_bytes, 10);
        assert_eq!(res.first, 1);
        assert_eq!(res.last, 37);
        assert_eq!(res.n_words, 8);
        assert_eq!(res.word_offs[7], 28);
    }
}
