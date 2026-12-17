"""p01lib: unique-valued images, references and checkers for the E0590 p01_footprint package (tc5_sem-interface kernels).

Value designs (exact in fp32/int32; D unique per (m, n) except fp4, where D is unique per column within a row):
  V16  (bf16, f16, tf32):            a[m,0]=m+1, a[m,1]=1; b[n,0]=1, b[n,1]=128n            -> D = m+1 + 128n
  V8F  (e4m3, e5m2, mxf8):           a[m,j]=bit_j(m+1)*2^j, b[n,j]=1 (j<8); a[m,8+j]=128, b[n,8+j]=bit_j(n)*2^j -> D = m+1 + 128n
  V8I  (s8, u8):                     a[m,0]=m, b[n,0]=1; a[m,1]=64, b[n,1]=2(n&63); a[m,2..5]=64, b[n,2..5]=32(n>>6) -> D = m + 128n
  VF4  (e2m1 f8f6f4, mxf4, nvf4):    19 slots encode n (products 1,2,4,8,16,16x2,16x4,16x8), slot 19: a=0.5(m%4), b=0.5
                                     -> D = n + 0.25(m%4)   (e2m1 max product 36 and K<=64 cannot make D unique over 128x256)
Smem: A at byte 0, B at 48 KiB, K-major no swizzle, LBO=128, SBO=256 (32 B of K per row = 2 core matrices).
TS A in TMEM image columns [0, 8) (= TMEM rel 256..263), lane = D lane of row m; scale factors (block-scaled) in image cols 128..255 = 1.0.
"""
import numpy as np, struct, math
from semlib import bf16_code, f16_code, tf32_code, e4m3_code, e5m2_code, e2m1_code, pack_elems
from cfglib import idesc_dense, idesc_bs, sdesc

SENT = 0x7fc0dead
POISON8 = 0x44          # poison byte: decodes nonzero in every format (E2M3 low-6-bits 0b000100 = 0.5)
LO, HI = sdesc(128, 256)

def dec_mini(code, ebits, mbits, bias):
    s = -1.0 if (code >> (ebits + mbits)) & 1 else 1.0
    e = (code >> mbits) & ((1 << ebits) - 1); m = code & ((1 << mbits) - 1)
    if e == 0: return s * m / (1 << mbits) * 2.0 ** (1 - bias)
    return s * (1 + m / (1 << mbits)) * 2.0 ** (e - bias)

# kind -> (family, form base, idesc(M,N), K, bits, value design, is_int, block-scaled, sf one byte)
KINDS = {
 'bf16': ('h', lambda M, N: idesc_dense(M, N, 1, 1, 1), 16, 16, 'V16', False, False, None),
 'f16':  ('h', lambda M, N: idesc_dense(M, N, 1, 0, 0), 16, 16, 'V16', False, False, None),
 'tf32': ('h', lambda M, N: idesc_dense(M, N, 1, 2, 2), 8, 32, 'V16', False, False, None),
 'e4m3': ('q', lambda M, N: idesc_dense(M, N, 1, 0, 0), 32, 8, 'V8F', False, False, None),
 'e5m2': ('q', lambda M, N: idesc_dense(M, N, 1, 1, 1), 32, 8, 'V8F', False, False, None),
 'e2m1': ('q', lambda M, N: idesc_dense(M, N, 1, 5, 5), 32, 4, 'VF4', False, False, None),
 's8':   ('i', lambda M, N: idesc_dense(M, N, 2, 1, 1), 32, 8, 'V8I', True, False, None),
 'u8':   ('i', lambda M, N: idesc_dense(M, N, 2, 0, 0), 32, 8, 'V8I', True, False, None),
 'mxf8': ('qs', lambda M, N: idesc_bs(M, N, 0, 0, 1), 32, 8, 'V8F', False, True, 0x7f),
 'mxf4': ('o2', lambda M, N: idesc_bs(M, N, 1, 1, 1), 64, 4, 'VF4', False, True, 0x7f),
 'nvf4': ('o4', lambda M, N: idesc_bs(M, N, 1, 1, 0), 64, 4, 'VF4', False, True, 0x38),
}
CODEC = {'bf16': bf16_code, 'f16': f16_code, 'tf32': tf32_code, 'e4m3': e4m3_code, 'e5m2': e5m2_code, 'mxf8': e4m3_code,
         'e2m1': e2m1_code, 'mxf4': e2m1_code, 'nvf4': e2m1_code}
DECODE = {'bf16': lambda c: struct.unpack('<f', struct.pack('<I', c << 16))[0],
          'f16': lambda c: float(np.array([c], np.uint16).view(np.float16)[0]),
          'tf32': lambda c: struct.unpack('<f', struct.pack('<I', c))[0],
          'e4m3': lambda c: dec_mini(c, 4, 3, 7), 'mxf8': lambda c: dec_mini(c, 4, 3, 7), 'e5m2': lambda c: dec_mini(c, 5, 2, 15),
          'e2m1': lambda c: dec_mini(c, 2, 1, 1), 'mxf4': lambda c: dec_mini(c, 2, 1, 1), 'nvf4': lambda c: dec_mini(c, 2, 1, 1)}

def values(kind):
    """A (128 x K), B (256 x K) float/int value matrices for the kind's design."""
    fam, idf, K, bits, des, isint, bs, sf1 = KINDS[kind]
    A = np.zeros((128, K)); B = np.zeros((256, K))
    m = np.arange(128); n = np.arange(256)
    if des == 'V16':
        A[:, 0] = m + 1; A[:, 1] = 1; B[:, 0] = 1; B[:, 1] = 128 * n
    elif des == 'V8F':
        for j in range(8):
            A[:, j] = ((m + 1) >> j & 1) * 2.0 ** j; B[:, j] = 1
            A[:, 8 + j] = 128; B[:, 8 + j] = (n >> j & 1) * 2.0 ** j
    elif des == 'V8I':
        A[:, 0] = m; B[:, 0] = 1; A[:, 1] = 64; B[:, 1] = 2 * (n & 63)
        for j in range(2, 6): A[:, j] = 64; B[:, j] = 32 * (n >> 6)
    elif des == 'VF4':
        slots = [(1, 1, 0), (1, 2, 1), (1, 4, 2), (2, 4, 3), (4, 4, 4)] + [(4, 4, 5)] * 2 + [(4, 4, 6)] * 4 + [(4, 4, 7)] * 8
        for s, (wa, wb, bit) in enumerate(slots):   # a = wa (row-constant), b = wb * bit_bit(n); bit 0 slot uses b = bit (wb=1)
            A[:, s] = wa; B[:, s] = wb * (n >> bit & 1)
        assert len(slots) == 19
        A[:, 19] = 0.5 * (m % 4); B[:, 19] = 0.5
    return A, B

def ref(kind, M, N, A=None, B=None):
    if A is None: A, B = values(kind)
    return A[:M] @ B[:N].T   # exact (small ints / quarters)

def codes(kind, X):
    fam, idf, K, bits, des, isint, bs, sf1 = KINDS[kind]
    if isint: return (X.astype(np.int64) & 0xff)
    f = CODEC[kind]
    C = np.vectorize(lambda v: f(float(v)))(X).astype(np.int64)
    back = np.vectorize(lambda c: DECODE[kind](int(c)))(C)
    assert np.array_equal(back, X), ('codec not exact', kind)
    return C

def chunk16(C):
    """fp4 f8f6f4 SS container: 16 elements bit-packed LSB-first into the first 8 B of each 16-B chunk."""
    R, K = C.shape; out = np.zeros((R, K), np.uint8)
    for r in range(R):
        for c0 in range(0, K, 16):
            bits = 0
            for i in range(16): bits |= int(C[r, c0 + i]) << (4 * i)
            for b in range(8): out[r, c0 + b] = (bits >> (8 * b)) & 0xff
    return out

def smem_rows(kind, C):
    """row codes -> 32 bytes per row (the K extent of one MMA)."""
    fam, idf, K, bits, des, isint, bs, sf1 = KINDS[kind]
    if kind == 'e2m1': b = chunk16(C)
    else: b = pack_elems(C, bits)
    assert b.shape[1] == 32, (kind, b.shape)
    return b

def ts_words(kind, C):
    """row codes -> 8 TMEM words per row (TS-A layout, E0589 §2.7)."""
    fam, idf, K, bits, des, isint, bs, sf1 = KINDS[kind]
    R = C.shape[0]; W = np.zeros((R, 8), np.uint64)
    if bits == 16:
        for j in range(8): W[:, j] = C[:, 2 * j] | (C[:, 2 * j + 1] << 16)
    elif bits == 32:
        for j in range(8): W[:, j] = C[:, j]
    elif bits == 8:
        for j in range(8): W[:, j] = sum(C[:, 4 * j + i] << (8 * i) for i in range(4))
    elif kind == 'e2m1':     # one element per byte, e2m1 code in bits [2:6) (decoded as E2M3 from the low 6 bits)
        for j in range(8): W[:, j] = sum((C[:, 4 * j + i] << 2) << (8 * i) for i in range(4))
    else:                    # mxf4/nvf4: 8 nibbles per column, nibble k%8
        for j in range(8): W[:, j] = sum(C[:, 8 * j + i] << (4 * i) for i in range(8))
    return W.astype(np.uint32)

def km_off(r, kb, lbo=128, sbo=256):
    return (r // 8) * sbo + (kb // 16) * lbo + (r % 8) * 16 + kb % 16

def put_mat(s, base, rows):
    R, KB = rows.shape
    for r in range(R):
        for kb in range(KB):
            s[base + km_off(r, kb)] = int(rows[r, kb])

def get_mat(s, base, R, KB=32):
    out = np.zeros((R, KB), np.uint8)
    for r in range(R):
        for kb in range(KB): out[r, kb] = s[base + km_off(r, kb)]
    return out

def dlane(m, M):
    return m if M == 128 else 32 * (m // 16) + m % 16

class Img:
    def __init__(self):
        self.s = bytearray(96 * 1024)
        self.t = np.zeros((128, 256), dtype=np.uint32)

def make_img(kind, ts=False, M=128):
    """SS image: real A and B in smem, TMEM A region poisoned. TS image: smem A region poisoned, real A in TMEM at the D lanes of M,
    other lanes poisoned. Block-scaled: image cols 128..255 = scale 1.0 bytes."""
    fam, idf, K, bits, des, isint, bs, sf1 = KINDS[kind]
    A, B = values(kind)
    CA, CB = codes(kind, A), codes(kind, B)
    im = Img()
    P = POISON8 * 0x01010101
    put_mat(im.s, 48 * 1024, smem_rows(kind, CB))
    if ts:
        for i in range(0, 48 * 1024): im.s[i] = POISON8
        im.t[:, 0:8] = P
        W = ts_words(kind, CA)
        for m in range(M): im.t[dlane(m, M), 0:8] = W[m]
    else:
        put_mat(im.s, 0, smem_rows(kind, CA))
        im.t[:, 0:8] = P
    if bs: im.t[:, 128:256] = sf1 * 0x01010101
    return im, A, B, CA, CB

def verify_img(kind, im, ts, M, CA, CB):
    """CPU round-trip: the bytes the MMA will read decode back to the intended codes."""
    got_b = get_mat(im.s, 48 * 1024, 256)
    assert np.array_equal(got_b, smem_rows(kind, CB)), 'B image'
    if ts:
        W = ts_words(kind, CA)
        for m in range(M): assert np.array_equal(im.t[dlane(m, M), 0:8], W[m]), 'TS A image'
        used = {dlane(m, M) for m in range(M)}
        for L in range(128):
            if L not in used: assert (im.t[L, 0:8] == POISON8 * 0x01010101).all()
        assert all(b == POISON8 for b in im.s[0:4096])
    else:
        assert np.array_equal(get_mat(im.s, 0, 128), smem_rows(kind, CA)), 'A image'
    return True

def expected_dump(kind, M, N, A, B, nmma=1, ncols=256):
    """full 128 x 256 expected TMEM dump as uint32: D on the M lane map, sentinel elsewhere."""
    fam, idf, K, bits, des, isint, bs, sf1 = KINDS[kind]
    E = np.full((128, ncols), SENT, np.uint32)
    R = nmma * ref(kind, M, N, A, B)
    if isint: vals = R.astype(np.int64).astype(np.int32).view(np.uint32)
    else: vals = R.astype(np.float32).view(np.uint32)
    for m in range(M): E[dlane(m, M), :N] = vals[m]
    return E

def score(D, E):
    """(number of mismatching words, total words)."""
    return int((D != E).sum()), int(E.size)

def unique_checks(kind, M, N, A, B):
    R = ref(kind, M, N, A, B)
    cols_distinct_per_row = all(len(set(R[m])) == N for m in range(M))
    all_distinct = len(set(R.ravel().tolist())) == M * N
    sent = struct.unpack('<f', struct.pack('<I', SENT))[0]
    return dict(cols_distinct_per_row=cols_distinct_per_row, all_cells_distinct=all_distinct, sentinel_is_nan=math.isnan(sent))
