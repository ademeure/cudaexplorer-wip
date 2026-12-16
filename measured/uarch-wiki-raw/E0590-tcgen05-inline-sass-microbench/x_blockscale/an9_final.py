# EXP9 final check of the fitted block-scaled accumulation models on ALL 16384 cells per test (exp9_arith.pkl):
#  fp4 kinds (UTCOMMA 2X/4X): chunk model C(F2): for each 16-element K chunk c (its block's scale product s_c, es_c = exponent of
#     sfa + exponent of sfb), P_c = exact sum_k a*b * s_c; each P_c truncated toward zero to a multiple of 2^(max_c es_c - F2); sum exact; RZ to fp32.
#  mxf8 (UTCQMMA+SF, one 32-element block): dense-style model G(F): each product a*b*s truncated toward zero to 2^(max_k(ea+eb) + es - F); sum; RZ32.
import sys, os, pickle, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
__file__ = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exp9_arith.py')
src = open(__file__).read(); exec(src.split("print('tests'")[0])
exec('from fractions import Fraction\n' + src.split('from fractions import Fraction')[1].split('FS = [')[0])
res = pickle.load(open(f'{HERE}/exp9_arith.pkl', 'rb'))
def eexp(v, kind): return max(math.floor(math.log2(abs(v))), 0 if KIND[kind]['ebits'] == 4 else -6)
out = {}
for t, (st, D, T) in zip(tests, res):
    k = KIND[t['kind']]; nb = k['nblk']; bk = k['blk']; f = D[:, :N].view(np.float32)
    Fs = (34, 35, 36) if k['ebits'] == 4 else (24, 25, 26)
    ok = {F: 0 for F in Fs}; ok_rz = 0; tot = 0; nonfinite = 0; miss = []
    for m in range(128):
        for n in range(N):
            hw = float(f[m, n])
            if not math.isfinite(hw): nonfinite += 1; continue
            H = to_int(hw); tot += 1
            if k['ebits'] == 4:
                chunks = []
                for j in range(nb):
                    sa_, sb_ = t['sav'][m, j], t['sbv'][n, j]; sc = sa_ * sb_
                    es = math.floor(math.log2(sa_)) + math.floor(math.log2(sb_))
                    for s0 in range(j * bk, (j + 1) * bk, 16):
                        chunks.append((sum(to_int(float(t['av'][m, kk]) * float(t['bv'][n, kk]) * sc) for kk in range(s0, s0 + 16)), es))
                E = max(es for _, es in chunks) - EMIN
                for F in Fs: ok[F] += rz32_int(sum(trunc_grid(S, E - F) for S, _ in chunks)) == H
                ok_rz += rz32_int(sum(S for S, _ in chunks)) == H
            else:
                sa_, sb_ = t['sav'][m, 0], t['sbv'][n, 0]; sc = sa_ * sb_
                es = math.floor(math.log2(sa_)) + math.floor(math.log2(sb_))
                terms = [(to_int(float(t['av'][m, kk]) * float(t['bv'][n, kk]) * sc), eexp(float(t['av'][m, kk]), t['kind']) + eexp(float(t['bv'][n, kk]), t['kind']))
                         for kk in range(32) if t['av'][m, kk] != 0 and t['bv'][n, kk] != 0]
                if not terms: 
                    for F in Fs: ok[F] += H == 0
                    ok_rz += H == 0; continue
                E = max(e for _, e in terms) + es - EMIN
                for F in Fs: ok[F] += rz32_int(sum(trunc_grid(v, E - F) for v, _ in terms)) == H
                ok_rz += rz32_int(sum(v for v, _ in terms)) == H
            if ok[Fs[1]] < tot and len(miss) < 5: miss.append((m, n, hw))
    out[t['name']] = dict(cells=tot, nonfinite=nonfinite, model={str(F): ok[F] for F in Fs}, exact_then_rz=ok_rz, first_misses_of_middle_F=miss)
    print(t['name'], out[t['name']], flush=True)
json.dump(out, open(f'{HERE}/an9_final.json', 'w'), indent=1)
