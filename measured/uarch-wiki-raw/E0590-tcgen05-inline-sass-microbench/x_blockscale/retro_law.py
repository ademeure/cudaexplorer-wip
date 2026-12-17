# Retrodiction (protocol 4b/4d) of the block-scaled accumulation laws over every stored arithmetic cell of this topic.
# Generic: decodes A, B (smem image), SFA/SFB (TMEM image, layout of R1/x_sparse) and idesc from each test's (cfg, img), predicts D,
# compares with the stored D (pkl). Laws:
#  LAW-Q (UTCQMMA+SF, mxf8f6f4 1X): p_k = a_k b_k s (s = sfa*sfb), E = max over nonzero p_k of (ea_k + eb_k) + es,
#         each p_k truncated toward zero to a multiple of 2^(E-25), summed exactly, RZ to fp32.
#  LAW-O (UTCOMMA 2X/4X): 16-element K chunks c, P_c = s_c * sum a b (exact); E = max es_c over chunks with >= 1 nonzero product;
#         P_c truncated toward zero to a multiple of 2^(E-35); summed exactly; RZ to fp32.
#  es = sum of the two scales' exponent fields (ue8m0: code-127; ue4m3: floor(log2(value))). Any NaN scale code -> NaN.
# Reports, per source file, hits/cells and the commit rate: cells where the law differs from exact-then-RZ32, and how many it got.
import sys, os, pickle, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bslib import *
from fractions import Fraction
EMIN = -400
def to_int(x):
    fr = Fraction(x) * (Fraction(2) ** -EMIN); assert fr.denominator == 1, x; return int(fr)
def rz32_int(S):
    if S == 0: return 0
    s = -1 if S < 0 else 1; a = abs(S); p = a.bit_length() - 1
    lsb = max(p - 23, (-149 - EMIN))
    if lsb > 0: a = (a >> lsb) << lsb
    return s * a
def tz(x, g):
    if g <= 0: return x
    s = -1 if x < 0 else 1; return s * ((abs(x) >> g) << g)
FMT = {0: (4, 3, 7), 1: (5, 2, 15), 2: (3, 4, 3), 3: (2, 3, 1), 4: (3, 2, 3), 5: (2, 1, 1)}
def dec(c, eb, mb, bias):
    s = -1.0 if (c >> (eb + mb)) & 1 else 1.0
    e = (c >> mb) & ((1 << eb) - 1); m = c & ((1 << mb) - 1)
    if e == 0: return s * m / (1 << mb) * 2.0 ** (1 - bias), 1 - bias
    return s * (1 + m / (1 << mb)) * 2.0 ** (e - bias), e - bias
def decode_rows(simg, base, R, form, fmt):
    off = km_offsets(R, 32) + base
    by = np.frombuffer(bytes(simg), np.uint8)[off]          # R x 32 bytes
    vals = []; exps = []
    for r in range(R):
        if form.startswith('o'):                              # e2m1 nibbles, 64 elements
            cs = []
            for b in by[r]: cs += [int(b) & 0xf, int(b) >> 4]
            vv = [dec(c, 2, 1, 1) for c in cs]
        else:
            eb, mb, bias = FMT[fmt]; nb = 1 + eb + mb
            if nb == 8: cs = [int(b) for b in by[r]]
            else:
                cs = []
                for c0 in range(0, 32, 16):
                    bits = int.from_bytes(bytes(by[r, c0:c0 + 16]), 'little')
                    cs += [(bits >> (i * nb)) & ((1 << nb) - 1) for i in range(16)]
            vv = [dec(c, eb, mb, bias) for c in cs]
        vals.append([v for v, _ in vv]); exps.append([e for _, e in vv])
    return vals, exps
def sf_val(code, sf):
    if sf == 1: return (float('nan'), 0) if code == 0xff else (2.0 ** (code - 127), code - 127)
    v = e4m3_val(code & 0x7f)
    return (v, math.floor(math.log2(v)) if v > 0 else None)
def run(tests, res, label, form_of):
    hit = tot = commit = commit_hit = nanc = 0; misses = []
    for t, (st, D, T) in zip(tests, res):
        if st != 'ok': continue
        cfg = t['cfg']; img = t['img']; form = form_of(t)
        idesc = cfg[0]; N = ((idesc >> 17) & 0x3f) * 8
        af = (idesc >> 7) & 7; bf = (idesc >> 10) & 7; sf = (idesc >> 23) & 1; asf = (idesc >> 29) & 3; bsf = (idesc >> 4) & 3
        Av, Ae = decode_rows(img.s, cfg[1] & 0x7fffffff, 128, form, af)
        Bv, Be = decode_rows(img.s, cfg[4], N, form, bf)
        nblk, bk = (1, 32) if form.startswith('q') else ((2, 32) if form.startswith('o2') else (4, 16))
        sfa_c = (cfg[9] & 0xffff) - 256; sfb_c = (cfg[10] & 0xffff) - 256
        f = D[:, :N].view(np.float32)
        for m in range(128):
            wa = int(img.t[m, sfa_c + m // 32])
            SA = [sf_val((wa >> (8 * (asf + j))) & 0xff, sf) for j in range(nblk)]
            for n in range(N):
                wb = int(img.t[32 * (m // 32) + n % 32, sfb_c + n // 32])
                SB = [sf_val((wb >> (8 * (bsf + j))) & 0xff, sf) for j in range(nblk)]
                hw = float(f[m, n]); tot += 1
                if any(math.isnan(x[0]) for x in SA + SB):
                    nanc += 1; hit += math.isnan(hw); continue
                if form.startswith('q'):
                    s = SA[0][0] * SB[0][0]; es = SA[0][1] + SB[0][1]
                    terms = [(to_int(Av[m][k] * Bv[n][k] * s), Ae[m][k] + Be[n][k]) for k in range(32) if Av[m][k] * Bv[n][k] != 0]
                    exact = sum(v for v, _ in terms)
                    if terms:
                        E = max(e for _, e in terms) + es - EMIN
                        pred = rz32_int(sum(tz(v, E - 25) for v, _ in terms))
                    else: pred = 0
                else:
                    chunks = []
                    for j in range(nblk):
                        s = SA[j][0] * SB[j][0]; es = (SA[j][1] or 0) + (SB[j][1] or 0)
                        for c0 in range(j * bk, (j + 1) * bk, 16):
                            nz = any(Av[m][k] * Bv[n][k] != 0 for k in range(c0, c0 + 16))
                            P = sum(to_int(Av[m][k] * Bv[n][k] * s) for k in range(c0, c0 + 16))
                            chunks.append((P, es, nz and s != 0))
                    exact = sum(P for P, _, _ in chunks)
                    refs = [es for _, es, nz in chunks if nz]
                    pred = rz32_int(sum(tz(P, max(refs) - EMIN - 35) for P, _, _ in chunks)) if refs else 0
                if not math.isfinite(hw): continue
                H = to_int(hw); ok = pred == H; hit += ok
                if pred != rz32_int(exact):
                    commit += 1; commit_hit += ok
                if not ok and len(misses) < 8: misses.append((t.get('name'), m, n, hw, float(Fraction(pred) * Fraction(2) ** EMIN)))
    r = dict(cells=tot, hits=hit, nan_cells=nanc, law_differs_from_exactRZ=commit, hits_where_law_differs=commit_hit, misses=misses)
    print(label, r, flush=True)
    return r
def load(script, pkl, filt=None):
    __file__ = os.path.join(HERE, script)
    g = {'__file__': __file__, '__name__': 'retro'}
    exec(open(__file__).read().split("print('tests'")[0].split('cache = f')[0], g)
    tests = g['tests']; res = pickle.load(open(os.path.join(HERE, pkl), 'rb'))
    pairs = [(t, r) for t, r in zip(tests, res) if (filt is None or filt(t))]
    return [p[0] for p in pairs], [p[1] for p in pairs]
OUT = {}
form_of = lambda t: t['form']
for script, pkl, filt, label in [
        ('exp9_arith.py', 'exp9_arith.pkl', None, 'exp9 random (all kinds)'),
        ('exp13_ref.py', 'exp13.pkl', None, 'exp13 grid-reference'),
        ('exp14_nvf4ref.py', 'exp14.pkl', None, 'exp14 nvf4 grid-reference'),
        ('exp11_predict.py', 'exp11.pkl', None, 'exp11 zero-data big-scale block'),
        ('exp7_follow.py', 'exp7.pkl', lambda t: t.get('sub') == 'b', 'exp7 accframe'),
        ('exp3_fmt.py', 'exp3_fmt.pkl', lambda t: t.get('typ') == 'align', 'exp3 align'),
        ('exp5_f6f4.py', 'exp5_f6f4.pkl', lambda t: t.get('model'), 'exp5 mxf8f6f4 all formats'),
        ('exp12_nvf4grid.py', 'exp12.pkl', None, 'exp12 nvf4 zero-data block')]:
    try:
        tests, res = load(script, pkl, filt)
        OUT[label] = run(tests, res, label, form_of)
    except Exception as ex:
        import traceback; traceback.print_exc(); OUT[label] = dict(error=str(ex)[:300])
json.dump(OUT, open(os.path.join(HERE, 'retro_law.json'), 'w'), indent=1, default=str)
