//! Pure-Rust FIPS 180-4 SHA-256 implementation (std only).

const K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5,
    0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
    0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3,
    0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
    0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc,
    0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
    0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
    0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
    0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13,
    0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
    0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3,
    0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
    0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5,
    0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208,
    0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
];

const H0: [u32; 8] = [
    0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a,
    0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19,
];

pub struct Sha256 {
    state: [u32; 8],
    len_bytes: u64,
    buf: [u8; 64],
    buf_len: usize,
}

impl Sha256 {
    #[inline]
    pub fn new() -> Self {
        Self {
            state: H0,
            len_bytes: 0,
            buf: [0u8; 64],
            buf_len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.len_bytes = self.len_bytes.wrapping_add(data.len() as u64);

        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            if data.len() < need {
                self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buf[self.buf_len..64].copy_from_slice(&data[..need]);
            let block = self.buf;
            compress_blocks(&mut self.state, &block);
            self.buf_len = 0;
            data = &data[need..];
        }

        let aligned = (data.len() / 64) * 64;
        if aligned > 0 {
            compress_blocks(&mut self.state, &data[..aligned]);
            data = &data[aligned..];
        }

        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.len_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            compress_blocks(&mut self.state, &block);
            self.buf_len = 0;
        }

        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        compress_blocks(&mut self.state, &block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
#[inline]
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

#[inline]
fn compress_blocks(state: &mut [u32; 8], data: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("sha")
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // Safety: CPU features verified at runtime above.
            unsafe {
                compress_blocks_sha_ni(state, data);
            }
            return;
        }
    }
    for chunk in data.chunks_exact(64) {
        let mut block = [0u8; 64];
        block.copy_from_slice(chunk);
        compress_scalar(state, &block);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse4.1,ssse3")]
unsafe fn compress_blocks_sha_ni(state: &mut [u32; 8], data: &[u8]) {
    use std::arch::x86_64::*;

    let shuf_mask = _mm_set_epi64x(0x0c0d_0e0f_0809_0a0bu64 as i64, 0x0405_0607_0001_0203u64 as i64);

    let mut abef = _mm_set_epi32(state[0] as i32, state[1] as i32, state[4] as i32, state[5] as i32);
    let mut cdgh = _mm_set_epi32(state[2] as i32, state[3] as i32, state[6] as i32, state[7] as i32);

    for chunk in data.chunks_exact(64) {
        let abef_save = abef;
        let cdgh_save = cdgh;

        let p = chunk.as_ptr() as *const __m128i;
        let mut msg0 = _mm_shuffle_epi8(_mm_loadu_si128(p), shuf_mask);
        let mut msg1 = _mm_shuffle_epi8(_mm_loadu_si128(p.add(1)), shuf_mask);
        let mut msg2 = _mm_shuffle_epi8(_mm_loadu_si128(p.add(2)), shuf_mask);
        let mut msg3 = _mm_shuffle_epi8(_mm_loadu_si128(p.add(3)), shuf_mask);

        macro_rules! kvec {
            ($idx:expr) => {
                _mm_set_epi32(
                    K[$idx + 3] as i32,
                    K[$idx + 2] as i32,
                    K[$idx + 1] as i32,
                    K[$idx] as i32,
                )
            };
        }

        // Rounds 0..3
        let msg = _mm_add_epi32(msg0, kvec!(0));
        cdgh = _mm_sha256rnds2_epu32(cdgh, abef, msg);
        abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(msg, 0x0E));

        // Rounds 4..7
        let msg = _mm_add_epi32(msg1, kvec!(4));
        cdgh = _mm_sha256rnds2_epu32(cdgh, abef, msg);
        abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(msg, 0x0E));
        msg0 = _mm_sha256msg1_epu32(msg0, msg1);

        // Rounds 8..11
        let msg = _mm_add_epi32(msg2, kvec!(8));
        cdgh = _mm_sha256rnds2_epu32(cdgh, abef, msg);
        abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(msg, 0x0E));
        msg1 = _mm_sha256msg1_epu32(msg1, msg2);

        // Rounds 12..63 (13 * 4 rounds)
        for r in (12..64).step_by(16) {
            let mut m = [msg0, msg1, msg2, msg3];
            // Step A: r..r+3 using msg3
            let msg = _mm_add_epi32(m[3], kvec!(r));
            cdgh = _mm_sha256rnds2_epu32(cdgh, abef, msg);
            let tmp = _mm_alignr_epi8(m[3], m[2], 4);
            m[0] = _mm_add_epi32(m[0], tmp);
            m[0] = _mm_sha256msg2_epu32(m[0], m[3]);
            abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(msg, 0x0E));
            m[2] = _mm_sha256msg1_epu32(m[2], m[3]);

            if r + 4 < 64 {
                // Step B: r+4..r+7 using m[0]
                let msg = _mm_add_epi32(m[0], kvec!(r + 4));
                cdgh = _mm_sha256rnds2_epu32(cdgh, abef, msg);
                let tmp = _mm_alignr_epi8(m[0], m[3], 4);
                m[1] = _mm_add_epi32(m[1], tmp);
                m[1] = _mm_sha256msg2_epu32(m[1], m[0]);
                abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(msg, 0x0E));
                m[3] = _mm_sha256msg1_epu32(m[3], m[0]);

                // Step C: r+8..r+11 using m[1]
                let msg = _mm_add_epi32(m[1], kvec!(r + 8));
                cdgh = _mm_sha256rnds2_epu32(cdgh, abef, msg);
                let tmp = _mm_alignr_epi8(m[1], m[0], 4);
                m[2] = _mm_add_epi32(m[2], tmp);
                m[2] = _mm_sha256msg2_epu32(m[2], m[1]);
                abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(msg, 0x0E));
                m[0] = _mm_sha256msg1_epu32(m[0], m[1]);

                // Step D: r+12..r+15 using m[2]
                let msg = _mm_add_epi32(m[2], kvec!(r + 12));
                cdgh = _mm_sha256rnds2_epu32(cdgh, abef, msg);
                let tmp = _mm_alignr_epi8(m[2], m[1], 4);
                m[3] = _mm_add_epi32(m[3], tmp);
                m[3] = _mm_sha256msg2_epu32(m[3], m[2]);
                abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(msg, 0x0E));
                m[1] = _mm_sha256msg1_epu32(m[1], m[2]);
            }
            msg0 = m[0];
            msg1 = m[1];
            msg2 = m[2];
            msg3 = m[3];
        }

        abef = _mm_add_epi32(abef, abef_save);
        cdgh = _mm_add_epi32(cdgh, cdgh_save);
    }

    let mut out_abef = [0i32; 4];
    let mut out_cdgh = [0i32; 4];
    _mm_storeu_si128(out_abef.as_mut_ptr() as *mut __m128i, abef);
    _mm_storeu_si128(out_cdgh.as_mut_ptr() as *mut __m128i, cdgh);

    state[0] = out_abef[3] as u32;
    state[1] = out_abef[2] as u32;
    state[2] = out_cdgh[3] as u32;
    state[3] = out_cdgh[2] as u32;
    state[4] = out_abef[1] as u32;
    state[5] = out_abef[0] as u32;
    state[6] = out_cdgh[1] as u32;
    state[7] = out_cdgh[0] as u32;
}

#[inline]
fn compress_scalar(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        let j = i * 4;
        w[i] = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;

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

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(digest: [u8; 32]) -> String {
        let mut s = String::with_capacity(64);
        for b in digest {
            s.push_str(&format!("{b:02x}"));
        }
        s
    }

    #[test]
    fn nist_vectors() {
        assert_eq!(
            hex(sha256_bytes(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(sha256_bytes(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex(sha256_bytes(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn streaming_and_one_million_a() {
        let mut h = Sha256::new();
        let chunk = [b'a'; 1000];
        for _ in 0..1000 {
            h.update(&chunk);
        }
        assert_eq!(
            hex(h.finalize()),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );

        let mut h2 = Sha256::new();
        h2.update(b"ab");
        h2.update(b"");
        h2.update(b"c");
        assert_eq!(
            hex(h2.finalize()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn matches_scalar_across_all_lengths() {
        for len in 0..=300 {
            let data: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) & 0xff) as u8).collect();
            let mut h = Sha256::new();
            h.update(&data);
            let fast = h.finalize();

            let mut state = H0;
            let mut buf = Vec::from(data.as_slice());
            let bit_len = (buf.len() as u64) * 8;
            buf.push(0x80);
            while (buf.len() % 64) != 56 {
                buf.push(0);
            }
            buf.extend_from_slice(&bit_len.to_be_bytes());
            for ch in buf.chunks_exact(64) {
                let mut blk = [0u8; 64];
                blk.copy_from_slice(ch);
                compress_scalar(&mut state, &blk);
            }
            let mut scalar = [0u8; 32];
            for (i, w) in state.iter().enumerate() {
                scalar[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
            }
            assert_eq!(fast, scalar, "mismatch at len={len}");
        }
    }
}
