"""an_e1.py: score every e1 case against its model variants (bit-exact per cell). Writes e1_result.json."""
import sys, pickle, json, functools
sys.path.insert(0, '<scratch>/tc5/x_num2')
import n2lib
n2lib.decode = functools.lru_cache(maxsize=None)(n2lib.decode)
from n2lib import *
tag = sys.argv[1] if len(sys.argv) > 1 else 'e1'
only = sys.argv[2].split(',') if len(sys.argv) > 2 else None
cs = pickle.load(open(f'{X}/{tag}_cases.pkl', 'rb')); hw = pickle.load(open(f'{X}/{tag}_hw.pkl', 'rb'))
try: R = json.load(open(f'{X}/{tag}_result.json'))
except Exception: R = {}
def neg_codes(Cd, fmt, flag):
    if not flag: return Cd
    eb, mb, _ = FMT[fmt] if fmt != 'tf32' else (8, 23, 127)
    return Cd ^ (1 << (eb + mb))
for c in cs:
    name = c['name']
    if only and name not in only: continue
    st, D, T = hw[name]
    if st != 'ok':
        R[name] = dict(status=st, error=D); print(name, 'ERR', D[:200]); continue
    if c.get('int_case'):
        continue
    A, B = c['A'], c['B']
    if c.get('neg'):
        na, nb = c['neg']
    else: na = nb = 0
    res = dict(status='ok', idesc=hex(c['idesc']), func=c['func'], scores={}, cells=int(D.size))
    preds = {}
    for vn, kw in c['models'].items():
        kw = dict(kw); af = kw.pop('afmt', c['afmt']); bf_ = kw.pop('bfmt', c['bfmt'])
        AA, BB = A, B
        if vn == 'neg_applied': AA = neg_codes(A, af, na); BB = neg_codes(B, bf_, nb)
        p = model_D(AA, BB, c['C'], 64, afmt=af, bfmt=bf_, **kw)
        preds[vn] = p
        res['scores'][vn] = score(D, p)[0]
    for ln, (la, lb) in c.get('alt_layout', {}).items():
        kw = dict(list(c['models'].values())[0]); af = kw.pop('afmt', c['afmt']); bf_ = kw.pop('bfmt', c['bfmt'])
        if la is None and lb is None: continue
        p = model_D(A if la is None else la, B if lb is None else lb, c['C'], 64, afmt=af, bfmt=bf_, **kw)
        preds[ln] = p; res['scores'][ln] = score(D, p)[0]
    # discriminating cells between best variant and each other
    best = max(res['scores'], key=res['scores'].get)
    res['best'] = best
    res['disc_vs_best'] = {vn: int((preds[vn] != preds[best]).sum()) for vn in preds if vn != best}
    res['best_hits_on_disc'] = {vn: int(((preds[vn] != preds[best]) & (D == preds[best])).sum()) for vn in preds if vn != best}
    res['other_hits_on_disc'] = {vn: int(((preds[vn] != preds[best]) & (D == preds[vn])).sum()) for vn in preds if vn != best}
    miss = np.argwhere(D != preds[best])
    res['best_misses'] = [(int(i), int(j), hex(int(D[i, j])), hex(int(preds[best][i, j]))) for i, j in miss[:12]]
    R[name] = res
    print(name, res['scores'], 'best', best, 'disc', res['disc_vs_best'], 'misses', res['best_misses'][:4])
json.dump(R, open(f'{X}/{tag}_result.json', 'w'), indent=1)
