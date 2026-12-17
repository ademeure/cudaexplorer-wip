"""p8lib: p08_numerics helpers on tc5x_num2_1 (copied n2lib): general smem layouts (K-major none/128B/64B/32B, MN-major
none/128B/64B/32B; laws of E0589 §2.1), M=64/128, N up to 256, D-init image (C), law/alternative models, scoring."""
import sys, os, json, functools, pickle, zlib
import numpy as np
X = '<scratch>/tc5/x_p08_numerics'
sys.path.insert(0, X)
import n2lib
n2lib.decode = functools.lru_cache(maxsize=None)(n2lib.decode)
from n2lib import *          # FMT, NB, decode, encode_f, pack_row, Img, item, run, model_cell, round_bits, CUB, sdesc, idesc_dense

SWZ_S = {0: 0, 2: 128, 4: 64, 6: 32}
EB = {'bf16': 2, 'f16': 2, 'tf32': 4, 'e4m3': 1, 'e5m2': 1, 'e3m4': 1, 's8': 1, 'u8': 1}
KOF = {'bf16': 16, 'f16': 16, 'tf32': 8, 'e4m3': 32, 'e5m2': 32, 'e3m4': 32, 'e2m3': 32, 'e3m2': 32, 'e2m1': 32, 's8': 32, 'u8': 32}
JUNK = 0x31

def swz_phys(a, S, bo=0):
    a = np.asarray(a, dtype=np.int64)
    if S == 0: return a
    ph = ((a >> 7) - bo) & (S // 16 - 1)
    return a ^ (ph << 4)

def layout(major, swz, R, K, fmt):
    """-> (addr array [R, nbytes_per_row] for K-major packed bytes or [R, K, eb] for MN-major element bytes, lbo, sbo, extent)."""
    S = SWZ_S[swz]
    if major == 'K':
        Kb = 32
        r = np.arange(R)[:, None]; kb = np.arange(Kb)[None, :]
        if S == 0:
            lbo, sbo = 128, 256
            a = (r // 8) * sbo + (kb // 16) * lbo + (r % 8) * 16 + kb % 16
            ext = ((R + 7) // 8) * sbo
        else:
            lbo, sbo = 128, 8 * S
            a = swz_phys((r // 8) * sbo + (r % 8) * S + kb, S)
            ext = ((R + 7) // 8) * sbo
        return a, lbo, sbo, ext
    eb = EB[fmt]; assert fmt in EB, fmt
    nkg = K // 8
    mb = (np.arange(R) * eb)[:, None, None] + np.arange(eb)[None, None, :]
    k = np.arange(K)[None, :, None]
    if S == 0:
        lbo, sbo = 128, 128 * nkg
        a = (mb // 16) * sbo + (k // 8) * lbo + (k % 8) * 16 + mb % 16
        ext = ((R * eb + 15) // 16) * sbo
    else:
        sbo = 8 * S; lbo = nkg * 8 * S
        a = swz_phys((mb // S) * lbo + (k // 8) * sbo + (k % 8) * S + mb % S, S)
        ext = ((R * eb + S - 1) // S) * lbo
    return a, lbo, sbo, ext

def put(buf, start, major, swz, codes, fmt):
    R, K = codes.shape
    a, lbo, sbo, ext = layout(major, swz, R, K, fmt)
    buf[start:start + ext] = bytes([JUNK]) * ext
    if major == 'K':
        rows = np.array([list(pack_row(r, fmt)) for r in codes], np.uint8)
        b = np.frombuffer(bytes(buf), np.uint8).copy(); b[(a + start).ravel()] = rows.ravel(); buf[:] = b.tobytes()
    else:
        eb = EB[fmt]
        by = ((np.asarray(codes, np.int64)[:, :, None] >> (8 * np.arange(eb))[None, None, :]) & 0xff).astype(np.uint8)
        b = np.frombuffer(bytes(buf), np.uint8).copy(); b[(a + start).ravel()] = by.ravel(); buf[:] = b.tobytes()
    return lbo, sbo, ext

def read_codes(buf, start, major, swz, R, K, fmt):
    """inverse of put (for alternative-layout controls): decode R x K codes reading the image under (major, swz)."""
    a, *_ = layout(major, swz, R, K, fmt)
    b = np.frombuffer(bytes(buf), np.uint8)
    if major == 'K':
        rows = b[(a + start)]          # R x 32 bytes
        nb = NB[fmt]; out = np.zeros((R, K), np.int64)
        for r in range(R):
            raw = bytes(rows[r])
            if nb in (8, 16, 32):
                w = nb // 8
                out[r] = [int.from_bytes(raw[i * w:(i + 1) * w], 'little') for i in range(K)]
            else:
                for c0 in range(0, K, 16):
                    v = int.from_bytes(raw[(c0 // 16) * 16:(c0 // 16) * 16 + 16], 'little')
                    for i in range(16): out[r, c0 + i] = (v >> (i * nb)) & ((1 << nb) - 1)
        return out
    eb = EB[fmt]
    by = b[(a + start)].astype(np.int64)        # R x K x eb
    return (by << (8 * np.arange(eb))[None, None, :]).sum(-1)

def lane_of_row(M, m):
    return m if M == 128 else 32 * (m // 16) + m % 16

def law_kw(afmt, bfmt, f16acc, **over):
    kw = dict(F=25, zero_anchor='excl', sub_anchor='den', c_trunc=True, c_anchor=True, xmin=-133, ovf='inf',
              omode='rne' if f16acc else 'rz', ofmt='f16' if f16acc else 'f32', cfmt='f16' if f16acc else 'f32',
              nan_out=0x7fff if f16acc else 0x7fffffff, afmt=afmt, bfmt=bfmt)
    kw.update(over); return kw

def flip(codes, fmt):
    if fmt == 'tf32': return np.asarray(codes, np.int64) ^ (1 << 31)
    eb, mb, _ = FMT[fmt]
    return np.asarray(codes, np.int64) ^ (1 << (eb + mb))

def model(A, B, C, kw):
    """A [M,K], B [N,K], C [M,N] u32 or None -> [M,N] uint32."""
    M, N = A.shape[0], B.shape[0]
    out = np.zeros((M, N), np.uint32)
    for m in range(M):
        for n in range(N):
            out[m, n] = model_cell(A[m], B[n], None if C is None else int(C[m, n]), **kw)
    return out

def to_lanes(Dmn, M, N, base):
    """place an [M,N] prediction into a 128x256 copy of base (unwritten cells keep base)."""
    full = np.array(base, np.uint32).copy()
    for m in range(M): full[lane_of_row(M, m), :N] = Dmn[m]
    return full

def save_json(obj, path):
    json.dump(obj, open(path, 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
