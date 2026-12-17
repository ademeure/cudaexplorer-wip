"""retro.py: apply the final dense-float law mechanically to every float cell of e1..e4 (all kinds/forms run here) and report
hits / misses (named). Law: products exact; X = max over NONZERO products of (Ea+Eb) [subnormal/zero exponent = 1-bias, zero
products excluded] and C's exponent (subnormal C -> -126); X := max(X, -133); every product and C truncated toward zero to
2^(X-25); exact sum; f32 out: RZ, overflow -> +-inf; f16 out (c_format 0): RNE, overflow -> +-inf; zero sum -> +0;
NaN -> 0x7fffffff (f32) / 0x00007fff (f16); tf32 inputs truncated to 10 mantissa bits; idesc negate bits flip the operand sign."""
import sys, pickle, json, functools
sys.path.insert(0, '<scratch>/tc5/x_num2')
import n2lib
n2lib.decode = functools.lru_cache(maxsize=None)(n2lib.decode)
from n2lib import *
tags = sys.argv[1].split(',') if len(sys.argv) > 1 else ['e1', 'e2', 'e3', 'e4']
out = {}; tot_hit = tot = 0
def flip(Cd, fmt):
    eb, mb, _ = FMT[fmt] if fmt != 'tf32' else (8, 23, 127)
    return np.asarray(Cd, np.int64) ^ (1 << (eb + mb))
for tag in tags:
    try: cs = pickle.load(open(f'{X}/{tag}_cases.pkl', 'rb')); hw = pickle.load(open(f'{X}/{tag}_hw.pkl', 'rb'))
    except Exception as e: print(tag, 'missing', e); continue
    for c in cs:
        name = c['name']
        if c.get('int_case') or name.startswith('major'): continue
        st, D, T = hw[name]
        if st != 'ok': continue
        idesc = c['idesc']; cf = (idesc >> 4) & 3
        f16 = cf == 0
        A, B = c['A'], c['B']
        if (idesc >> 13) & 1: A = flip(A, c['afmt'])
        if (idesc >> 14) & 1: B = flip(B, c['bfmt'])
        kw = dict(F=25, zero_anchor='excl', sub_anchor='den', c_trunc=True, c_anchor=True, xmin=-133, ovf='inf',
                  omode='rne' if f16 else 'rz', ofmt='f16' if f16 else 'f32', cfmt='f16' if f16 else 'f32',
                  nan_out=0x7fff if f16 else 0x7fffffff, afmt=c['afmt'], bfmt=c['bfmt'])
        p = model_D(A, B, c['C'] if c['mode'] == 1 else None, 64, **kw)
        h, n = score(D, p)
        miss = np.argwhere(D != p)
        out[f'{tag}:{name}'] = dict(file=f'{tag}_hw.pkl', hits=h, cells=n, misses=[(int(i), int(j), hex(int(D[i, j])), hex(int(p[i, j]))) for i, j in miss[:20]])
        tot_hit += h; tot += n
        print(f'{tag}:{name}', h, '/', n, out[f'{tag}:{name}']['misses'][:3])
out['TOTAL'] = dict(hits=tot_hit, cells=tot)
print('TOTAL', tot_hit, '/', tot)
json.dump(out, open(f'{X}/retro_result.json', 'w'), indent=1)
