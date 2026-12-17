"""cases.py: case definitions for the num2 experiments. Each case: dict(name, func, idesc, afmt, bfmt, A (128xK codes),
B (64xK codes), C (128x64 u32 D-init bits or None), mode, models={variant: model_cell kwargs}, risky)."""
import numpy as np
from n2lib import FMT, QCODE, idesc_dense, encode_f

def rnd(rng, fmt, elo, ehi, shape, sign=True, full=False):
    """random normal codes of fmt with unbiased exponent in [elo, ehi]; tf32 container: fp32 bits (low 13 zero unless full)."""
    if fmt in ('tf32', 'f32'):
        E = rng.integers(elo, ehi + 1, shape) + 127
        m = rng.integers(0, 1 << 23, shape)
        if fmt == 'tf32' and not full: m &= ~((1 << 13) - 1)
        s = rng.integers(0, 2, shape) if sign else np.zeros(shape, np.int64)
        return ((s << 31) | (E << 23) | m).astype(np.int64)
    eb, mb, bias = FMT[fmt]
    E = np.clip(rng.integers(elo, ehi + 1, shape) + bias, 1, (1 << eb) - 1 - (0 if fmt in ('e4m3', 'e3m4', 'e2m3', 'e3m2', 'e2m1') else 1))
    m = rng.integers(0, 1 << mb, shape)
    if fmt in ('e4m3', 'e3m4'):
        m = np.where(E == (1 << eb) - 1, np.minimum(m, (1 << mb) - 2), m)
    s = rng.integers(0, 2, shape) if sign else np.zeros(shape, np.int64)
    return ((s << (eb + mb)) | (E << mb) | m).astype(np.int64)

KOF = {'bf16': 16, 'f16': 16, 'tf32': 8, 'e4m3': 32, 'e5m2': 32, 'e3m4': 32, 'e2m3': 32, 'e3m2': 32, 'e2m1': 32, 's8': 32, 'u8': 32}
def f32b(v): return int(np.float32(v).view(np.uint32))

def build(seed=58020):
    rng = np.random.default_rng(seed)
    cases = []
    BASE = dict(F=25, zero_anchor='excl', sub_anchor='den', c_trunc=True, c_anchor=True, omode='rz', ovf='inf')
    def M(**kw): d = dict(BASE); d.update(kw); return d
    # ---------- (1a) C much smaller than the anchor: truncated to the grid? (bf16) ----------
    K = 16
    A = np.zeros((128, K), np.int64); B = np.zeros((64, K), np.int64)
    u = rnd(rng, 'bf16', 0, 0, 128, sign=False)
    A[:, 0] = u; A[:, 1] = u | 0x8000
    A[:, 2] = [f for f in rnd(rng, 'bf16', 0, 0, 128)]
    A[:, 2] = (A[:, 2] & ~(0xff << 7)) | ((127 - (np.arange(128) % 12)) << 7)
    B[:, 0] = encode_f(1.0, 'bf16'); B[:, 1] = encode_f(1.0, 'bf16')
    B[:, 2] = rnd(rng, 'bf16', 0, 0, 64); B[:, 2] = (B[:, 2] & ~(0xff << 7)) | ((127 - (np.arange(64) % 12)) << 7)
    ec = -(np.arange(128)[:, None] % 12) - (np.arange(64)[None, :] % 12) + rng.integers(-2, 3, (128, 64))
    C = ((rng.integers(0, 2, (128, 64)) << 31) | ((ec + 127) << 23) | rng.integers(0, 1 << 23, (128, 64))).astype(np.int64)
    cases.append(dict(name='c_small_bf16', func='sem2_h_ss', idesc=idesc_dense(128, 64, 1, 1, 1), afmt='bf16', bfmt='bf16', A=A, B=B, C=C, mode=1,
                      models={'c_trunc': M(), 'c_exact': M(c_trunc=False), 'c_trunc_F24': M(F=24), 'c_trunc_F26': M(F=26)}))
    # ---------- (1b) C dominating (bf16): products truncated to 2^(eC-25)? ----------
    A = rnd(rng, 'bf16', -3, 3, (128, K)); B = rnd(rng, 'bf16', -3, 3, (64, K))
    ec = 6 + (np.arange(128)[:, None] + 3 * np.arange(64)[None, :]) % 30
    C = ((rng.integers(0, 2, (128, 64)) << 31) | ((ec + 127) << 23) | rng.integers(0, 1 << 23, (128, 64))).astype(np.int64)
    cases.append(dict(name='c_dom_bf16', func='sem2_h_ss', idesc=idesc_dense(128, 64, 1, 1, 1), afmt='bf16', bfmt='bf16', A=A, B=B, C=C, mode=1,
                      models={'c_anchor': M(), 'c_not_in_anchor': M(c_anchor=False), 'c_anchor_exactC': M(c_trunc=False)}))
    # ---------- (1c) C small, tf32 and f16 inputs (C behaviour for other kinds) ----------
    for fmt, af, kk in (('tf32', 2, 8), ('f16', 0, 16)):
        A = np.zeros((128, kk), np.int64); B = np.zeros((64, kk), np.int64)
        one = encode_f(1.0, fmt)
        if fmt == 'tf32':
            u = rnd(rng, 'tf32', 0, 0, 128, sign=False); A[:, 0] = u; A[:, 1] = u | (1 << 31)
            a2 = rnd(rng, 'tf32', 0, 0, 128); A[:, 2] = (a2 & ~(0xff << 23)) | ((127 - (np.arange(128) % 12)) << 23)
            b2 = rnd(rng, 'tf32', 0, 0, 64); B[:, 2] = (b2 & ~(0xff << 23)) | ((127 - (np.arange(64) % 12)) << 23)
        else:
            u = rnd(rng, 'f16', 0, 0, 128, sign=False); A[:, 0] = u; A[:, 1] = u | 0x8000
            a2 = rnd(rng, 'f16', 0, 0, 128); A[:, 2] = (a2 & ~(0x1f << 10)) | ((15 - (np.arange(128) % 12)) << 10)
            b2 = rnd(rng, 'f16', 0, 0, 64); B[:, 2] = (b2 & ~(0x1f << 10)) | ((15 - (np.arange(64) % 12)) << 10)
        B[:, 0] = one; B[:, 1] = one
        ec = -(np.arange(128)[:, None] % 12) - (np.arange(64)[None, :] % 12) + rng.integers(-2, 3, (128, 64))
        C = ((rng.integers(0, 2, (128, 64)) << 31) | ((ec + 127) << 23) | rng.integers(0, 1 << 23, (128, 64))).astype(np.int64)
        cases.append(dict(name=f'c_small_{fmt}', func='sem2_h_ss', idesc=idesc_dense(128, 64, 1, af, af), afmt=fmt, bfmt=fmt, A=A, B=B, C=C, mode=1,
                          models={'c_trunc': M(), 'c_exact': M(c_trunc=False)}))
    # ---------- (2a) zero products in the anchor (bf16): 0 x 2^E ----------
    A = rnd(rng, 'bf16', -10, -6, (128, K)); B = rnd(rng, 'bf16', -10, -6, (64, K))
    A[:, 0] = np.where(np.arange(128) % 2, 0x8000, 0x0000)
    B[:, 0] = (127 + 127 - np.arange(64)) << 7
    cases.append(dict(name='zero_anchor_bf16', func='sem2_h_ss', idesc=idesc_dense(128, 64, 1, 1, 1), afmt='bf16', bfmt='bf16', A=A, B=B, C=None, mode=3,
                      models={'excl': M(), 'zero_E=1-bias': M(zero_anchor='den'), 'zero_E=-bias': M(zero_anchor='mbias')}))
    # ---------- (2b) subnormal operand anchor (bf16): sub x 2^E, cancelled pair + fine products ----------
    A = np.zeros((128, K), np.int64); B = np.zeros((64, K), np.int64)
    sub = (np.arange(128) % 127) + 1
    A[:, 0] = sub; A[:, 1] = sub | 0x8000
    En = 127 - (np.arange(64) % 8)
    B[:, 0] = En << 7; B[:, 1] = En << 7
    # fine products around s_act - 12: a ~ 2^(log2(sub)-133+E - 12 - eb), choose eb = 0 => a exponent varies with cell; use per-row
    lg = np.floor(np.log2(sub)).astype(int) - 133      # actual exponent of the subnormal
    for k in (2, 3, 4, 5):
        ea = lg + 120 - 12 + rng.integers(-3, 4, 128)  # a * b(2^(E-120)) ~ 2^(lg+E-12)
        A[:, k] = (rng.integers(0, 2, 128) << 15) | ((ea + 127) << 7) | rng.integers(0, 128, 128)
        eb = En - 120
        B[:, k] = ((eb + 127) << 7) | rng.integers(0, 128, 64)
    cases.append(dict(name='sub_anchor_bf16', func='sem2_h_ss', idesc=idesc_dense(128, 64, 1, 1, 1), afmt='bf16', bfmt='bf16', A=A, B=B, C=None, mode=3,
                      models={'sub_E=1-bias': M(), 'sub_E=actual': M(sub_anchor='act'), 'sub_den_F26': M(F=26)}))
    # ---------- (3) tf32 B operand truncation ----------
    A = rnd(rng, 'tf32', -2, 2, (128, 8)); B = rnd(rng, 'tf32', -2, 2, (64, 8), full=True)
    cases.append(dict(name='tf32_B_low_bits', func='sem2_h_ss', idesc=idesc_dense(128, 64, 1, 2, 2), afmt='tf32', bfmt='tf32', A=A, B=B, C=None, mode=3,
                      models={'trunc10': M(), 'rne10': M(tf32_mode='rne'), 'keep23': M(tf32_keep=23), 'keep11': M(tf32_keep=11)}))
    A2 = rnd(rng, 'tf32', -2, 2, (128, 8), full=True)
    cases.append(dict(name='tf32_AB_low_bits', func='sem2_h_ss', idesc=idesc_dense(128, 64, 1, 2, 2), afmt='tf32', bfmt='tf32', A=A2, B=B, C=None, mode=3,
                      models={'trunc10': M(), 'rne10': M(tf32_mode='rne'), 'keep23': M(tf32_keep=23)}))
    # ---------- (4) f16 accumulator (cfmt 0) with f16 inputs ----------
    A = rnd(rng, 'f16', -3, 4, (128, K)); B = rnd(rng, 'f16', -3, 4, (64, K))
    F16M = {'f32grid_rz': M(ofmt='f16'), 'f32grid_rne': M(ofmt='f16', omode='rne'), 'exact_rz': M(ofmt='f16', F=200),
            'exact_rne': M(ofmt='f16', F=200, omode='rne'), 'F13_rz': M(ofmt='f16', F=13), 'F14_rz': M(ofmt='f16', F=14),
            'F12_rz': M(ofmt='f16', F=12), 'F16_rz': M(ofmt='f16', F=16), 'F11_rz': M(ofmt='f16', F=11),
            'f32grid_rz_ovfmax': M(ofmt='f16', ovf='max')}
    cases.append(dict(name='f16acc_f16in', func='sem2_h_ss', idesc=idesc_dense(128, 64, 0, 0, 0), afmt='f16', bfmt='f16', A=A, B=B, C=None, mode=3,
                      models=F16M, ofmt='f16'))
    # with C (f16 in low half); high half garbage on odd rows
    Cv = rnd(rng, 'f16', -2, 9, (128, 64))
    C = Cv | np.where(np.arange(128)[:, None] % 2 == 1, 0xabcd << 16, 0)
    cases.append(dict(name='f16acc_f16in_C', func='sem2_h_ss', idesc=idesc_dense(128, 64, 0, 0, 0), afmt='f16', bfmt='f16', A=A, B=B, C=C, mode=1,
                      models={k: dict(v, cfmt='f16') for k, v in F16M.items()} | {'c_exact_rz': M(ofmt='f16', cfmt='f16', c_trunc=False)}, ofmt='f16'))
    # overflow in f16 accumulator: large f16 values
    A = rnd(rng, 'f16', 4, 10, (128, K)); B = rnd(rng, 'f16', 0, 6, (64, K), sign=False); A = A & 0x7fff
    A[::2] = A[::2] | 0x8000
    cases.append(dict(name='f16acc_ovf', func='sem2_h_ss', idesc=idesc_dense(128, 64, 0, 0, 0), afmt='f16', bfmt='f16', A=A, B=B, C=None, mode=3,
                      models={'rz_inf': M(ofmt='f16'), 'rz_max': M(ofmt='f16', ovf='max'), 'rne_inf': M(ofmt='f16', omode='rne')}, ofmt='f16'))
    # ---------- (5) specials for h kinds: NaN/Inf/overflow, fp32 subnormal outputs ----------
    for fmt, af, kk in (('bf16', 1, 16), ('f16', 0, 16), ('tf32', 2, 8)):
        if fmt == 'bf16': sp = [0x7f80, 0xff80, 0x7fc0, 0x7fc1, 0x7f81, 0xffc0, 0x0000, 0x8000, 0x7f7f, 0xff7f, 0x3f80, 0x0001]
        elif fmt == 'f16': sp = [0x7c00, 0xfc00, 0x7e00, 0x7e01, 0x7c01, 0xfe00, 0x0000, 0x8000, 0x7bff, 0xfbff, 0x3c00, 0x0001]
        else: sp = [0x7f800000, 0xff800000, 0x7fc00000, 0x7fc00001, 0x7f800001, 0xffc00000, 0, 0x80000000, 0x7f7fe000, 0xff7fe000, 0x3f800000, 0x00002000]
        A = rnd(rng, fmt, -2, 2, (128, kk)); B = rnd(rng, fmt, -2, 2, (64, kk))
        A[:, 0] = [sp[m % 12] for m in range(128)]
        B[:, 0] = [sp[(n // 1) % 12] for n in range(64)]
        A[:, 1] = np.where(np.arange(128) >= 96, sp[8], A[:, 1])        # rows 96..: big * normal => maybe overflow with big B
        B[:, 1] = np.where(np.arange(64) >= 48, sp[8], B[:, 1])
        Cs = np.zeros((128, 64), np.int64) + f32b(0.5)
        Csp = [0x7f800000, 0xff800000, 0x7fc00000, 0x7fc01234, 0x7f800001, 0xffffffff, 0x7f7fffff, 0xff7fffff]
        for i in range(128):
            if (i // 12) % 3 == 1: Cs[i, :] = [Csp[n % 8] for n in range(64)]
        C = Cs if fmt != 'f16' else Cs
        cases.append(dict(name=f'special_{fmt}', func='sem2_h_ss', idesc=idesc_dense(128, 64, 1, af, af), afmt=fmt, bfmt=fmt, A=A, B=B, C=C, mode=1,
                          models={'ieee_canonNaN_ovfinf': M(), 'ovf_max': M(ovf='max'), 'nan_7fc00000': M(nan_out=0x7fc00000)}))
    # fp32 subnormal outputs (bf16 products ~2^-140) and subnormal C
    A = rnd(rng, 'bf16', -75, -66, (128, K)); B = rnd(rng, 'bf16', -75, -66, (64, K))
    C = np.where((np.arange(128)[:, None] % 4) == 3, rng.integers(1, 1 << 23, (128, 64)) | (rng.integers(0, 2, (128, 64)) << 31), 0).astype(np.int64)
    cases.append(dict(name='subnormal_out_bf16', func='sem2_h_ss', idesc=idesc_dense(128, 64, 1, 1, 1), afmt='bf16', bfmt='bf16', A=A, B=B, C=C, mode=1,
                      models={'gradual': M(), 'ftz_out': M(ftz=True), 'sub_act': M(sub_anchor='act')}))
    # ---------- q kind: fp8 specials ----------
    for fmt in ('e4m3', 'e5m2'):
        if fmt == 'e4m3': sp = [0x7f, 0xff, 0x00, 0x80, 0x01, 0x81, 0x07, 0x08, 0x7e, 0xfe, 0x38, 0x04]
        else: sp = [0x7c, 0xfc, 0x7d, 0x7e, 0x7f, 0xfe, 0x00, 0x80, 0x01, 0x03, 0x7b, 0xfb]
        A = rnd(rng, fmt, -3, 3, (128, 32)); B = rnd(rng, fmt, -3, 3, (64, 32))
        A[:, 0] = [sp[m % 12] for m in range(128)]; B[:, 0] = [sp[n % 12] for n in range(64)]
        A[:, 1] = [sp[(m // 12) % 12] for m in range(128)]; B[:, 1] = [sp[(n * 5) % 12] for n in range(64)]
        Cs = np.zeros((128, 64), np.int64) + f32b(0.5)
        Csp = [0x7f800000, 0xff800000, 0x7fc01234, 0x7f7fffff]
        for i in range(128):
            if i % 5 == 4: Cs[i, :] = [Csp[n % 4] for n in range(64)]
        q = QCODE[fmt]
        cases.append(dict(name=f'special_{fmt}', func='sem2_q_ss', idesc=idesc_dense(128, 64, 1, q, q), afmt=fmt, bfmt=fmt, A=A, B=B, C=Cs, mode=1,
                          models={'ieee_canonNaN': M(), 'nan_7fc00000': M(nan_out=0x7fc00000)}))
    # fp8 all-subnormal data (value decode) and -0 sums
    A = rng.integers(0, 8, (128, 32)) | (rng.integers(0, 2, (128, 32)) << 7); B = rnd(rng, 'e4m3', -2, 6, (64, 32))
    A[0:8] = 0x80; B[0:4] = rnd(rng, 'e4m3', 0, 2, (4, 32), sign=False); B[4:8] = rnd(rng, 'e4m3', 0, 2, (4, 32), sign=False) | 0x80
    cases.append(dict(name='e4m3_subnormal_negzero', func='sem2_q_ss', idesc=idesc_dense(128, 64, 1, 0, 0), afmt='e4m3', bfmt='e4m3', A=A, B=B, C=None, mode=3,
                      models={'den': M(), 'ftz_in': M(ftz_in=True), 'neg0_sum': M(neg0=True)}))
    # e5m2 large exponents + zero/subnormal anchors
    A = rnd(rng, 'e5m2', -14, -10, (128, 32)); B = rnd(rng, 'e5m2', -14, -10, (64, 32))
    A[:, 0] = [[0x00, 0x80, 0x01, 0x02, 0x03, 0x04][m % 6] for m in range(128)]
    A[:, 1] = A[:, 0] ^ 0x80   # cancel pair for subnormals (zero pair stays zero)
    B[:, 0] = [(0x7b - (n % 32)) for n in range(64)]; B[:, 1] = B[:, 0]
    cases.append(dict(name='anchor_e5m2', func='sem2_q_ss', idesc=idesc_dense(128, 64, 1, 1, 1), afmt='e5m2', bfmt='e5m2', A=A, B=B, C=None, mode=3,
                      models={'excl_den': M(), 'zero_den': M(zero_anchor='den'), 'zero_mbias': M(zero_anchor='mbias'),
                              'sub_act': M(sub_anchor='act'), 'zero_den_sub_act': M(zero_anchor='den', sub_anchor='act')}))
    # ---------- (6) fp6 order inside chunk16 (A=e4m3 bytes, B fp6), mixed formats, e3m4 dense ----------
    for af, bf_ in (('e4m3', 'e2m3'), ('e4m3', 'e3m2'), ('e2m3', 'e4m3'), ('e5m2', 'e2m3'), ('e3m2', 'e2m1'), ('e2m1', 'e5m2'),
                    ('e4m3', 'e5m2'), ('e2m1', 'e2m3'), ('e3m4', 'e3m4'), ('e3m4', 'e2m1')):
        lo = {'e2m1': (0, 2), 'e2m3': (0, 2), 'e3m2': (-2, 4), 'e4m3': (-3, 3), 'e5m2': (-3, 3), 'e3m4': (-2, 4)}
        A = rnd(rng, af, *lo[af], (128, 32)); B = rnd(rng, bf_, *lo[bf_], (64, 32))
        mods = {'chunk16_lsb': M(afmt=af, bfmt=bf_)}
        def rev(Cd, fmt):
            if fmt not in ('e2m3', 'e3m2', 'e2m1'): return None
            R = Cd.copy()
            for c0 in (0, 16): R[:, c0:c0 + 16] = Cd[:, c0:c0 + 16][:, ::-1]
            return R
        cases.append(dict(name=f'mixed_{af}x{bf_}', func='sem2_q_ss', idesc=idesc_dense(128, 64, 1, QCODE[af], QCODE[bf_]), afmt=af, bfmt=bf_,
                          A=A, B=B, C=None, mode=3, models=mods, alt_layout={'msb_first_in_chunk': (rev(A, af), rev(B, bf_))}))
    # ---------- (7) int8: saturation / wrap with C near INT32 limits ----------
    A = rng.integers(-128, 128, (128, 32)); B = rng.integers(-128, 128, (64, 32))
    base = np.where(np.arange(128)[:, None] % 2 == 0, 2**31 - 1, -2**31)
    off = rng.integers(0, 600000, (128, 64)) * np.where(np.arange(128)[:, None] % 2 == 0, -1, 1)
    C = (base + off) & 0xffffffff
    for sat in (0, 1):
        cases.append(dict(name=f'i8_sat{sat}', func='sem2_i_ss', idesc=idesc_dense(128, 64, 2, 1, 1, sat=sat), afmt='s8', bfmt='s8',
                          A=A & 0xff, B=B & 0xff, C=C, mode=1, int_case=True, sat=sat))
    return cases
