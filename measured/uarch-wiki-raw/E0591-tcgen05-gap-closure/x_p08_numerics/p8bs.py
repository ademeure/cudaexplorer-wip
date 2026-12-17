"""p8bs: CORE 4 (LAW-O a priori on nvf4) + block-scaled reserved-bit cells on tc5_sem (sem_o4_ss / sem_qs_ss), cfg-only.
Design (extends x_blockscale/exp14): nvf4 M128 N256. Chunk 0 (k 0..15): A row has +1.0, -1.0 (rows with (m//16)%2==0), else zero;
B rows have 1.0 in chunk 0 except column group g=7 (zero). Chunk 1 (k 16..31): A has c=m%16 elements 0.5, B all 0.5.
SFA block0 per quadrant q=m//32 (SA0), SFB block0 per 32-column group g=n//32 (SB0, groups 4..7 at SFB columns sfb+4..7),
block-1 scales SA1 (per cfg) and SB1[g]. P1 = c*0.25*sa1*sb1 is truncated on 2^(E-F) with E from the chunks holding nonzero products.
Rival definitions: es = sum floor(log2 s) with F=35 (law as fitted) vs floor(log2(sa*sb)) with F=36; nonzero-A-element and
nonzero-B-element chunk rules; SFB wrap (n%128); exact sum."""
import sys, os, math
from fractions import Fraction as Fr
import numpy as np
X = '<scratch>/tc5/x_p08_numerics'
sys.path.insert(0, X + '/bs')
import semrun
from semrun import Img, sem_item, sem_cfg
from cfglib import sdesc
DESC = sdesc(128, 512)

def e4m3_val(c):
    c &= 0x7f                       # ue4m3: sign ignored (§4.4)
    e = (c >> 3) & 15; m = c & 7
    if c == 0x7f: return None
    return Fr(m, 8) * Fr(2) ** -6 if e == 0 else (1 + Fr(m, 8)) * Fr(2) ** (e - 7)

def flog2(x):
    x = Fr(x); e = x.numerator.bit_length() - x.denominator.bit_length()
    while Fr(2) ** e > x: e -= 1
    while Fr(2) ** (e + 1) <= x: e += 1
    return e

def km_offsets(R, Kb, LBO=128, SBO=512):
    r = np.arange(R)[:, None]; kb = np.arange(Kb)[None, :]
    return (r // 8) * SBO + (kb // 16) * LBO + (r % 8) * 16 + kb % 16

def place_fast(img, base, mat):
    R, Kb = mat.shape
    off = (km_offsets(R, Kb) + base).ravel()
    buf = np.frombuffer(bytes(img.s), dtype=np.uint8).copy(); buf[off] = mat.ravel().astype(np.uint8); img.s[:] = buf.tobytes()

SA0 = [0x78, 0x7c, 0x7e, 0x72]
SB0 = [0x78, 0x7e, 0x7c, 0x70, 0x7a, 0x76, 0x68, 0x78]
VARS = {'pow2': dict(SA1=0x01, SB1=[0x01, 0x01, 0x01, 0x01, 0x02, 0x03, 0x04, 0x01]),
        'npow2': dict(SA1=0x07, SB1=[0x05, 0x05, 0x05, 0x05, 0x06, 0x03, 0x07, 0x05])}

def nvf4_case(var):
    v = VARS[var]
    A = np.zeros((128, 64), np.int64); B = np.zeros((256, 64), np.int64)
    for m in range(128):
        c = m % 16; zero0 = (m // 16) % 2 == 1
        A[m, 16:16 + c] = 1
        if not zero0: A[m, 0] = 2; A[m, 1] = 10
    for n in range(256):
        g = n // 32
        if g != 7: B[n, 0:16] = 2
        B[n, 16:32] = 1
    pack = lambda M: (M[:, 0::2] | (M[:, 1::2] << 4)).astype(np.uint8)
    img = Img(); place_fast(img, 0, pack(A)); place_fast(img, 48 * 1024, pack(B))
    img.t[:] = 0x38383838
    for m in range(128):
        img.t[m, 128:132] = SA0[m // 32] | (v['SA1'] << 8) | (0x38 << 16) | (0x38 << 24)
    for L in range(128):
        for col in range(8):
            img.t[L, 192 + col] = SB0[col] | (v['SB1'][col] << 8) | (0x38 << 16) | (0x38 << 24)
    return A, B, img

def predict(var, rule='prod', edef='sum', F=35, wrap=False, exact=False):
    v = VARS[var]; out = np.zeros((128, 256), np.float64)
    for m in range(128):
        c = m % 16; zero0 = (m // 16) % 2 == 1; q = m // 32
        for n in range(256):
            g = n // 32; gs = g % 4 if (wrap and g >= 4) else g
            sa0, sb0 = e4m3_val(SA0[q]), e4m3_val(SB0[gs]); sa1, sb1 = e4m3_val(v['SA1']), e4m3_val(v['SB1'][gs])
            P1 = c * Fr(1, 4) * sa1 * sb1
            es = (lambda a, b: flog2(a) + flog2(b)) if edef == 'sum' else (lambda a, b: flog2(a * b))
            a0nz = not zero0; b0nz = g != 7
            inc0 = {'prod': a0nz and b0nz, 'Aelem': a0nz, 'Belem': b0nz, 'AorB': a0nz or b0nz}[rule]
            refs = ([es(sa1, sb1)] if c > 0 else []) + ([es(sa0, sb0)] if inc0 else [])
            if exact or not refs: out[m, n] = float(P1); continue
            g_ = Fr(2) ** (max(refs) - F)
            out[m, n] = float((P1 // g_) * g_)
    return out

MODELS = {'law_sumfloor_F35': dict(), 'prodexp_F36': dict(edef='prod', F=36), 'sumfloor_F34': dict(F=34),
          'sumfloor_F36': dict(F=36), 'prodexp_F35': dict(edef='prod', F=35), 'rule_nonzeroA': dict(rule='Aelem'),
          'rule_nonzeroB': dict(rule='Belem'), 'rule_AorB': dict(rule='AorB'), 'sfb_wrap_n%128': dict(wrap=True),
          'exact': dict(exact=True)}

def idesc_bsx(M, N, afmt, bfmt, sf_fmt, extra=0):
    return ((afmt & 7) << 7) | ((bfmt & 7) << 10) | (((N >> 3) & 0x3f) << 17) | ((sf_fmt & 1) << 23) | (((M >> 4) & 0x1f) << 24) | extra

def tests():
    T = []
    for var in VARS:
        A, B, img = nvf4_case(var)
        T.append(dict(name=f'nvf4_lawO_{var}', form='o4_ss', var=var, img=img,
                      cfg=sem_cfg(idesc_bsx(128, 256, 1, 1, 0), a_desc=DESC, b_desc=DESC, sfa_rel=384, sfb_rel=448)))
    # reserved bits 3 / 6 (dense c_format / sat positions) on block-scaled kinds: one per item
    A, B, img = nvf4_case('pow2')
    for b in (3, 6):
        T.append(dict(name=f'nvf4_bit{b}', form='o4_ss', var='pow2', img=img, risky=True,
                      cfg=sem_cfg(idesc_bsx(128, 256, 1, 1, 0, extra=1 << b), a_desc=DESC, b_desc=DESC, sfa_rel=384, sfb_rel=448)))
    im8 = Img(); place_fast(im8, 0, np.full((128, 32), 0x38, np.uint8)); place_fast(im8, 48 * 1024, np.full((256, 32), 0x38, np.uint8))
    im8.t[:] = 0x7f7f7f7f
    for m in range(128): im8.t[m, 128:132] = 0x7f7f7f00 | (127 + 3)       # SFA byte0 = 2^3 -> D = 32*8 = 256
    for b in (3, 6):
        T.append(dict(name=f'mxf8_bit{b}', form='qs_ss', img=im8, risky=True, expect_f32=256.0,
                      cfg=sem_cfg(idesc_bsx(128, 64, 0, 0, 1, extra=1 << b), a_desc=DESC, b_desc=DESC, sfa_rel=384, sfb_rel=448)))
    T.append(dict(name='mxf8_control', form='qs_ss', img=im8, expect_f32=256.0,
                  cfg=sem_cfg(idesc_bsx(128, 64, 0, 0, 1), a_desc=DESC, b_desc=DESC, sfa_rel=384, sfb_rel=448)))
    return T
