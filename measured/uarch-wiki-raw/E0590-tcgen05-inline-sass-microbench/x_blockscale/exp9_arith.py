# EXP9: block-scaled arithmetic with random data and random per-block scales (wide ranges), M=128 N=128, one MMA (!UPT).
# Models (exact integer arithmetic): terms t_k = a*b*sfa(blk)*sfb(blk);
#   RZ  : D = RZ32(sum t_k)       RN : D = RN32(sum t_k)
#   F=f : every term truncated toward zero to the grid 2^(emax - f) (emax = exponent of the largest |term| of the cell), summed, RZ32.
#   BLK : per-block sums exact, each RZ'd to fp32, then summed exactly and RZ'd (a two-level hypothesis).
import sys, os, pickle, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bslib import *
OUT = f'{HERE}/exp9_arith'
rng = np.random.default_rng(99)
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
def e2m1v(c): return (-1.0 if c & 8 else 1.0) * E2M1[c & 7]
def e4m3v(c): return e4m3_val(c)
N = 128
tests = []
for kind in ('nvf4', 'mx4x8', 'mxf4', 'mxf8'):
    k = KIND[kind]
    for seed in range(2):
        if k['ebits'] == 4:
            ac = rng.integers(0, 16, size=(128, 64)); bc = rng.integers(0, 16, size=(N, 64))
            Ab = (ac[:, 0::2] | (ac[:, 1::2] << 4)).astype(np.uint8); Bb = (bc[:, 0::2] | (bc[:, 1::2] << 4)).astype(np.uint8)
            av = np.vectorize(e2m1v)(ac); bv = np.vectorize(e2m1v)(bc)
        else:
            okc = [c for c in range(256) if (c & 0x7f) != 0x7f]
            ac = rng.choice(okc, size=(128, 32)); bc = rng.choice(okc, size=(N, 32))
            Ab = ac.astype(np.uint8); Bb = bc.astype(np.uint8)
            av = np.vectorize(e4m3v)(ac); bv = np.vectorize(e4m3v)(bc)
        nb = k['nblk']
        if k['sf'] == 1:
            sa = rng.integers(127 - 24, 127 + 24, size=(128, 4)); sb = rng.integers(127 - 24, 127 + 24, size=(N, 4))
            sav = 2.0 ** (sa - 127.0); sbv = 2.0 ** (sb - 127.0)
        else:
            sa = rng.integers(1, 0x7f, size=(128, 4)); sb = rng.integers(1, 0x7f, size=(N, 4))
            sav = np.vectorize(e4m3_val)(sa); sbv = np.vectorize(e4m3_val)(sb)
        img = Img(); place_fast(img, 0, Ab); place_fast(img, 48 * 1024, Bb)
        img.t[:] = ONE[k['sf']] * 0x01010101
        for m in range(128): img.t[m, 128 + m // 32] = sum(int(sa[m, b]) << (8 * b) for b in range(4))
        for L in range(128):
            for c in range(N // 32):
                n = 32 * c + L % 32
                img.t[L, 192 + c] = sum(int(sb[n, b]) << (8 * b) for b in range(4))
        cfg = sem_cfg(idesc_bsx(128, N, k['af'], k['bf'], k['sf']), a_desc=DESC, b_desc=DESC, sfa_rel=384, sfb_rel=448)
        tests.append(dict(name=f'{kind} random seed{seed}', kind=kind, form=k['form'], cfg=cfg, img=img, av=av, bv=bv, sav=sav, sbv=sbv, grp=kind))
print('tests', len(tests), file=sys.stderr)
cache = f'{OUT}.pkl'
if os.path.exists(cache): res = pickle.load(open(cache, 'rb'))
else:
    res = run_tests(tests, 'exp9', per_item=2, timeout=4.0)
    pickle.dump(res, open(cache, 'wb'), protocol=4)

from fractions import Fraction
EMIN = -400
def to_int(x):     # exact float -> integer on the 2^EMIN grid
    fr = Fraction(x) * (Fraction(2) ** -EMIN); assert fr.denominator == 1, x; return int(fr)
def rz32_int(S):
    """RZ to fp32 of S*2^EMIN, returned on the same integer grid (normal range only, fine here)."""
    if S == 0: return 0
    s = -1 if S < 0 else 1; a = abs(S); p = a.bit_length() - 1
    e = p + EMIN
    lsb = max(p - 23, (-149 - EMIN))           # fp32 ulp position (with denormals)
    if lsb > 0: a = (a >> lsb) << lsb
    return s * a
def rn32_int(S):
    if S == 0: return 0
    s = -1 if S < 0 else 1; a = abs(S); p = a.bit_length() - 1
    lsb = max(p - 23, (-149 - EMIN))
    if lsb <= 0: return S
    q, r = divmod(a, 1 << lsb); half = 1 << (lsb - 1)
    if r > half or (r == half and q & 1): q += 1
    return s * (q << lsb)
def trunc_grid(t, g):   # toward zero to multiple of 2^g (g = grid exponent relative to EMIN)
    if g <= 0: return t
    s = -1 if t < 0 else 1; return s * ((abs(t) >> g) << g)
FS = [23, 24, 25, 26, 27, 28, 30, 32, 36]
summary = {}
for t, (st, D, T) in zip(tests, res):
    if st != 'ok':
        summary[t['name']] = dict(status=st, err=D); print(t['name'], st, str(D)[:150]); continue
    k = KIND[t['kind']]; nb = k['nblk']; bk = k['blk']
    f = D[:, :N].view(np.float32)
    score = {'RZ': 0, 'RN': 0, 'BLK': 0}; score.update({f'F{F}': 0 for F in FS})
    misses = []
    for m in range(128):
        for n in range(N):
            terms = []; blocks = []
            for j in range(nb):
                sc = t['sav'][m, j] * t['sbv'][n, j]
                bt = [to_int(float(t['av'][m, kk]) * float(t['bv'][n, kk]) * sc) for kk in range(j * bk, (j + 1) * bk)]
                terms += bt; blocks.append(sum(bt))
            S = sum(terms); hw = float(f[m, n])
            if math.isnan(hw) or math.isinf(hw): continue
            H = to_int(hw)
            ok_rz = rz32_int(S) == H; score['RZ'] += ok_rz; score['RN'] += rn32_int(S) == H
            score['BLK'] += rz32_int(sum(rz32_int(b) for b in blocks)) == H
            nz = [abs(x) for x in terms if x]
            emax = max(nz).bit_length() - 1 if nz else 0
            for F in FS:
                g = emax - F
                score[f'F{F}'] += rz32_int(sum(trunc_grid(x, g) for x in terms)) == H
            if not ok_rz and len(misses) < 6: misses.append((m, n, hw, float(Fraction(rz32_int(S)) * Fraction(2) ** EMIN)))
    summary[t['name']] = dict(status='ok', score=score, cells=128 * N, rz_misses=misses)
    print(t['name'], score, 'RZ misses', misses[:3])
json.dump(summary, open(f'{OUT}_result.json', 'w'), indent=0, default=str)
