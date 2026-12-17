"""p8cases: all tc5x_num2_1 cells of p08_numerics (items 1 and 3). Each case: name, item, func, idesc, M, N, afmt, bfmt,
A [M,K], B [N,K] codes, lay=(Amajor, Aswz, Bmajor, Bswz), C [128,256] D-init u32 (mode 1) or None (mode 3 + sentinel),
f16acc, risky (own item), neg=(negA, negB)."""
import numpy as np
from p8lib import *

QF = {'e4m3': 0, 'e5m2': 1, 'e3m4': 2, 'e2m3': 3, 'e3m2': 4, 'e2m1': 5}
HF = {'f16': 0, 'bf16': 1, 'tf32': 2}
FUNC = {'f16': 'sem2_h_ss', 'bf16': 'sem2_h_ss', 'tf32': 'sem2_h_ss', 'u8': 'sem2_i_ss', 's8': 'sem2_i_ss'}

def fcode(fmt): return HF.get(fmt, QF.get(fmt, {'u8': 0, 's8': 1}.get(fmt)))
def func_of(fmt): return FUNC.get(fmt, 'sem2_q_ss')

def rcodes(rng, fmt, shape, elo=None, ehi=None, subfrac=0.05, zfrac=0.02):
    """random finite codes: for f8f6f4 any finite code; for 16/32-bit formats exponent in [elo, ehi] (+ subnormals, zeros)."""
    if fmt in ('e4m3', 'e5m2', 'e3m4', 'e2m3', 'e3m2', 'e2m1'):
        eb, mb, bias = FMT[fmt]; nb = 1 + eb + mb
        c = rng.integers(0, 1 << nb, shape)
        bad = np.zeros(shape, bool)
        for v in range(1 << nb):
            if decode(v, fmt)[0] != 'num': bad |= (c == v)
        c = np.where(bad, c & ~(1 << (nb - 2)), c)     # NaN/inf codes -> clear top exponent bit
        return c.astype(np.int64)
    if fmt == 'tf32':
        E = rng.integers(elo, ehi + 1, shape) + 127; m = rng.integers(0, 1 << 23, shape); s = rng.integers(0, 2, shape)
        c = (s << 31) | (E << 23) | m
        sub = rng.random(shape) < subfrac; c = np.where(sub, (s << 31) | rng.integers(1, 1 << 23, shape), c)
        z = rng.random(shape) < zfrac; c = np.where(z, s << 31, c)
        return c.astype(np.int64)
    eb, mb, bias = FMT[fmt]
    E = np.clip(rng.integers(elo, ehi + 1, shape) + bias, 1, (1 << eb) - 2); m = rng.integers(0, 1 << mb, shape)
    s = rng.integers(0, 2, shape)
    c = (s << (eb + mb)) | (E << mb) | m
    sub = rng.random(shape) < subfrac; c = np.where(sub, (s << (eb + mb)) | rng.integers(1, 1 << mb, shape), c)
    z = rng.random(shape) < zfrac; c = np.where(z, s << (eb + mb), c)
    return c.astype(np.int64)

def rC32(rng, elo, ehi, zfrac=1 / 16):
    E = rng.integers(elo, ehi + 1, (128, 256)) + 127
    C = (rng.integers(0, 2, (128, 256)) << 31) | (E << 23) | rng.integers(0, 1 << 23, (128, 256))
    C = np.where(rng.random((128, 256)) < zfrac, 0, C)
    return C.astype(np.uint32)

def rC16(rng, elo, ehi):
    lo = rcodes(rng, 'f16', (128, 256), elo, ehi, subfrac=0.05, zfrac=0.05)
    hi = rng.integers(0, 1 << 16, (128, 256))
    return ((hi << 16) | lo).astype(np.uint32)

RANGE = {'bf16': (-16, 8, -30, 22), 'f16': (-14, 6, -26, 14), 'tf32': (-40, 30, -60, 50), 'e4m3': (0, 0, -20, 16),
         'e5m2': (0, 0, -30, 30), 'e3m4': (0, 0, -12, 12), 'e2m3': (0, 0, -12, 12), 'e3m2': (0, 0, -12, 12), 'e2m1': (0, 0, -12, 12),
         'u8': (0, 0, 0, 0)}
F16C = {'f16': (-12, 5, -14, 12), 'e4m3': (0, 0, -14, 12), 'e5m2': (0, 0, -14, 14), 'e3m2': (0, 0, -14, 12)}

def mk(rng, name, item, fmt, M, N, lay=('K', 0, 'K', 0), f16acc=False, mode=1, neg=(0, 0), bfmt=None, extra_idesc=0,
       risky=False, cfmt=None, sat=0, bcode=None):
    bfmt = bfmt or fmt; K = KOF[fmt]
    if fmt in ('u8', 's8'):
        A = rng.integers(0, 256, (M, K)).astype(np.int64); B = rng.integers(0, 256, (N, K)).astype(np.int64)
        C = rng.integers(0, 1 << 32, (128, 256), dtype=np.uint64).astype(np.uint32)
    else:
        rA = (F16C if f16acc else RANGE)[fmt]; rB = (F16C if f16acc else RANGE)[bfmt]
        A = rcodes(rng, fmt, (M, K), rA[0], rA[1]); B = rcodes(rng, bfmt, (N, K), rB[0], rB[1])
        C = rC16(rng, rA[2], rA[3]) if f16acc else rC32(rng, rA[2], rA[3])
    if mode == 3: C = None
    cf = cfmt if cfmt is not None else (2 if fmt in ('u8', 's8') else (0 if f16acc else 1))
    idesc = idesc_dense(M, N, cf, fcode(fmt), fcode(bfmt) if bcode is None else bcode, a_major=int(lay[0] == 'MN'),
                        b_major=int(lay[2] == 'MN'), neg_a=neg[0], neg_b=neg[1], sat=sat) | extra_idesc
    return dict(name=name, item=item, func=func_of(fmt), idesc=idesc, M=M, N=N, afmt=fmt, bfmt=bfmt, A=A, B=B, lay=lay, C=C,
                mode=mode, f16acc=f16acc, neg=neg, risky=risky)

def build(seed=59008):
    rng = np.random.default_rng(seed)
    cs = []
    # ---------- item 1 (CORE 3): float law out of scope ----------
    I = 'core3'
    cs += [mk(rng, 'bf16_M128_N128_K', I, 'bf16', 128, 128),
           mk(rng, 'bf16_M128_N256_K', I, 'bf16', 128, 256),
           mk(rng, 'bf16_M128_N256_K128B', I, 'bf16', 128, 256, ('K', 2, 'K', 2)),
           mk(rng, 'bf16_M128_N256_K64B', I, 'bf16', 128, 256, ('K', 4, 'K', 4)),
           mk(rng, 'bf16_M128_N256_K32B', I, 'bf16', 128, 256, ('K', 6, 'K', 6)),
           mk(rng, 'bf16_M64_N256_K', I, 'bf16', 64, 256),
           mk(rng, 'bf16_M64_N128_K128B', I, 'bf16', 64, 128, ('K', 2, 'K', 2)),
           mk(rng, 'bf16_M128_N256_MN128B', I, 'bf16', 128, 256, ('MN', 2, 'MN', 2)),
           mk(rng, 'bf16_M128_N128_MNnone_MN64B', I, 'bf16', 128, 128, ('MN', 0, 'MN', 4)),
           mk(rng, 'bf16_M64_N64_MN32B_K', I, 'bf16', 64, 64, ('MN', 6, 'K', 0)),
           mk(rng, 'f16_M128_N256_K128B', I, 'f16', 128, 256, ('K', 2, 'K', 2)),
           mk(rng, 'f16_M128_N128_MNnone', I, 'f16', 128, 128, ('MN', 0, 'MN', 0)),
           mk(rng, 'f16_M128_N128_MN128B_MN64B', I, 'f16', 128, 128, ('MN', 2, 'MN', 4)),
           mk(rng, 'f16_M128_N64_MN32B', I, 'f16', 128, 64, ('MN', 6, 'MN', 6)),
           mk(rng, 'f16acc_f16_M128_N256_K', I, 'f16', 128, 256, f16acc=True),
           mk(rng, 'f16acc_f16_M128_N256_K64B', I, 'f16', 128, 256, ('K', 4, 'K', 4), f16acc=True),
           mk(rng, 'f16acc_f16_M64_N256_K32B', I, 'f16', 64, 256, ('K', 6, 'K', 6), f16acc=True),
           mk(rng, 'f16acc_f16_M128_N128_MN128B', I, 'f16', 128, 128, ('MN', 2, 'MN', 2), f16acc=True),
           mk(rng, 'tf32_M128_N256_K128B', I, 'tf32', 128, 256, ('K', 2, 'K', 2)),
           mk(rng, 'tf32_M64_N128_K', I, 'tf32', 64, 128),
           mk(rng, 'tf32_M128_N64_MNnone_mode3', I, 'tf32', 128, 64, ('MN', 0, 'MN', 0), mode=3),
           mk(rng, 'tf32_M128_N64_MN128B_C', I, 'tf32', 128, 64, ('MN', 2, 'MN', 2)),
           mk(rng, 'e4m3_M128_N256_K128B', I, 'e4m3', 128, 256, ('K', 2, 'K', 2)),
           mk(rng, 'e4m3_M64_N256_K', I, 'e4m3', 64, 256),
           mk(rng, 'f16acc_e4m3_M128_N256_K64B', I, 'e4m3', 128, 256, ('K', 4, 'K', 4), f16acc=True),
           mk(rng, 'e4m3_M128_N128_MN64B', I, 'e4m3', 128, 128, ('MN', 4, 'MN', 4)),
           mk(rng, 'e5m2_M128_N256_K32B', I, 'e5m2', 128, 256, ('K', 6, 'K', 6)),
           mk(rng, 'e2m1_M128_N256_K128B', I, 'e2m1', 128, 256, ('K', 2, 'K', 2)),
           mk(rng, 'f16acc_e3m2_M128_N256_K', I, 'e3m2', 128, 256, f16acc=True),
           mk(rng, 'e2m3_M128_N256_K64B', I, 'e2m3', 128, 256, ('K', 4, 'K', 4)),
           mk(rng, 'e3m4_M128_N256_K32B', I, 'e3m4', 128, 256, ('K', 6, 'K', 6)),
           mk(rng, 'f16acc_e5m2_M64_N128_K128B', I, 'e5m2', 64, 128, ('K', 2, 'K', 2), f16acc=True)]
    # ---------- item 3a (CORE 5): negate with C ----------
    I = 'core5_neg'
    for fmt in ('bf16', 'tf32', 'e4m3', 'e2m1'):
        cs.append(mk(rng, f'negA_C_{fmt}', I, fmt, 128, 64, neg=(1, 0)))
        cs.append(mk(rng, f'negB_C_{fmt}', I, fmt, 128, 64, neg=(0, 1)))
    cs.append(mk(rng, 'negAB_C_bf16', I, 'bf16', 128, 64, neg=(1, 1)))
    I = 'core5_neg_more'
    cs += [mk(rng, 'negA_C_f16', I, 'f16', 128, 64, neg=(1, 0)),
           mk(rng, 'negB_C_f16acc_f16', I, 'f16', 128, 64, neg=(0, 1), f16acc=True),
           mk(rng, 'negA_C_e5m2', I, 'e5m2', 128, 64, neg=(1, 0)),
           mk(rng, 'negB_C_e2m3', I, 'e2m3', 128, 64, neg=(0, 1)),
           mk(rng, 'negA_C_e3m2', I, 'e3m2', 128, 64, neg=(1, 0)),
           mk(rng, 'negB_C_e3m4', I, 'e3m4', 128, 64, neg=(0, 1))]
    # ---------- item 3b (CORE 5): legality cells, one per item ----------
    I = 'core5_legal'
    cs += [mk(rng, 'negA_u8', I, 'u8', 128, 64, neg=(1, 0), risky=True),
           mk(rng, 'negB_u8', I, 'u8', 128, 64, neg=(0, 1), risky=True)]
    for fmt in ('f16', 'tf32', 'e4m3'):
        for cf in (2, 3):
            cs.append(mk(rng, f'cfmt{cf}_{fmt}', I, fmt, 128, 64, cfmt=cf, risky=True))
    for fmt in ('f16', 'e5m2', 'e3m2', 'e3m4'):
        cs.append(mk(rng, f'sat_{fmt}_f32acc', I, fmt, 128, 64, sat=1, risky=True))
    for bc in (6, 7):
        cs.append(mk(rng, f'bfmt{bc}_e4m3', I, 'e4m3', 128, 64, bcode=bc, risky=True))
    return cs
