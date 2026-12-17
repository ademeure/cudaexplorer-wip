"""semlib: host model for tcgen05 semantics experiments (element codecs, smem layouts, reference D)."""
import numpy as np, struct

# ---------- element codecs (value -> code) for small exactly-representable values ----------
def bf16_code(v): return struct.unpack('<I', struct.pack('<f', float(v)))[0] >> 16
def f16_code(v): return int(np.float16(v).view(np.uint16))
def tf32_code(v): return struct.unpack('<I', struct.pack('<f', float(v)))[0]
def _mini(v, ebits, mbits, bias):
    """encode v exactly into sign|exp|mant (no inf/nan handling; values chosen exactly representable)."""
    s = 1 if v < 0 else 0; a = abs(v)
    if a == 0: return s << (ebits + mbits)
    import math
    e = math.floor(math.log2(a)); E = e + bias
    if E <= 0:  # subnormal
        m = round(a / 2 ** (1 - bias) * 2 ** mbits); E = 0
    else:
        m = round((a / 2 ** e - 1) * 2 ** mbits)
    assert 0 <= m < 2 ** mbits and E < 2 ** ebits, (v, E, m)
    return (s << (ebits + mbits)) | (E << mbits) | m
def e4m3_code(v): return _mini(v, 4, 3, 7)
def e5m2_code(v): return _mini(v, 5, 2, 15)
def e2m3_code(v): return _mini(v, 2, 3, 1)
def e3m2_code(v): return _mini(v, 3, 2, 3)
def e2m1_code(v): return _mini(v, 2, 1, 1)
def ue8m0_code(v):
    import math; return int(math.log2(v)) + 127
def ue4m3_code(v): return e4m3_code(v)

# ---------- layouts ----------
SWZ_BYTES = {0: 0, 1: 128, 2: 128, 4: 64, 6: 32}   # descriptor swizzle field -> atom row bytes (1 = 128B with 32B atom)

def kmajor_offsets(R, Kb, lbo, sbo, swz_mode=0):
    """byte offset (relative to matrix start) of (row r, k-byte kb) for a K-major operand. Kb = bytes of K per row
    covered by one MMA. no swizzle: core matrix 8 rows x 16 B; LBO = K-direction core-matrix stride, SBO = 8-row stride.
    swizzled: rows of S bytes, 8-row atom of 8*S bytes, SBO = atom stride along rows; 16 B chunk index XOR (row % (S/16))."""
    off = np.zeros((R, Kb), dtype=np.int64)
    S = SWZ_BYTES[swz_mode]
    for r in range(R):
        for kb in range(Kb):
            if S == 0:
                off[r, kb] = (r // 8) * sbo + (kb // 16) * lbo + (r % 8) * 16 + kb % 16
            else:
                assert Kb <= S
                a = (r // 8) * sbo + (r % 8) * S + kb
                ch = (a >> 4) & (S // 16 - 1)
                row = (a >> 7) & (S // 16 - 1) if S == 128 else ((a // S) % 8) & (S // 16 - 1)
                off[r, kb] = a  # unswizzled logical; swizzle applied on absolute address by place()
    return off

def swizzle_abs(addr, swz_mode):
    """CUTLASS Swizzle<B,4,3> on absolute (1024-aligned frame) byte addresses: 128B B=3, 64B B=2, 32B B=1."""
    S = SWZ_BYTES[swz_mode]
    if S == 0: return addr
    B = {128: 3, 64: 2, 32: 1}[S]
    return addr ^ (((addr >> 7) & ((1 << B) - 1)) << 4)

def place(img, base, mat_bytes, lbo, sbo, swz_mode=0):
    """write a K-major matrix (R x Kb bytes) into img (bytearray) at byte offset base."""
    R, Kb = mat_bytes.shape
    off = kmajor_offsets(R, Kb, lbo, sbo, swz_mode)
    for r in range(R):
        for kb in range(Kb):
            img[swizzle_abs(base + off[r, kb], swz_mode)] = int(mat_bytes[r, kb])

def pack_elems(codes, bits):
    """codes: R x K ints -> R x (K*bits/8) bytes (little-endian within a byte for sub-byte, 2/4 bytes for 16/32-bit)."""
    R, K = codes.shape
    if bits == 8: return codes.astype(np.uint8)
    if bits == 16:
        out = np.zeros((R, K * 2), dtype=np.uint8)
        out[:, 0::2] = codes & 0xff; out[:, 1::2] = (codes >> 8) & 0xff; return out
    if bits == 32:
        out = np.zeros((R, K * 4), dtype=np.uint8)
        for i in range(4): out[:, i::4] = (codes >> (8 * i)) & 0xff
        return out
    if bits == 4:
        out = np.zeros((R, K // 2), dtype=np.uint8)
        out[:] = (codes[:, 0::2] & 0xf) | ((codes[:, 1::2] & 0xf) << 4); return out
    raise ValueError(bits)

def f32(u): return np.array(u, dtype=np.uint32).view(np.float32)
def u32(f): return np.array(f, dtype=np.float32).view(np.uint32)
