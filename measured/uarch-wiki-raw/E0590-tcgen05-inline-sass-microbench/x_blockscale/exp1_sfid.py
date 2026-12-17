# EXP1: a_sf_id (idesc [29,31)) / b_sf_id ([4,6)) per kind and scale-vector size.
# Per (kind, operand X, sf_id, K-block j, pattern): A = 1.0 only in K-block j, B = 1.0, the other operand's SF = 1.0,
# the tested operand's SF words carry a (col,byte) or lane code everywhere in TMEM cols 256..511.
# D[m,n] / blk = the SF value used for block j -> decoded (col%32|16, byte) or lane.
import sys, os, pickle, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bslib import *
OUT = f'{HERE}/exp1_sfid'
kinds = sys.argv[1].split(',') if len(sys.argv) > 1 else ['mxf8', 'mxf4', 'nvf4', 'mx4x8']
tests = []
for kind in kinds:
    k = KIND[kind]; sf = k['sf']
    pats = ['cb', 'ln'] + (['lnhi'] if sf == 0 else [])
    for which in ('A', 'B'):
        for sfid in range(4):
            for j in range(k['nblk']):
                for pat in pats:
                    N = 64 if which == 'A' else 256
                    idesc = idesc_bsx(128, N, k['af'], k['bf'], sf, a_sf_id=sfid if which == 'A' else 0, b_sf_id=sfid if which == 'B' else 0)
                    img = Img()
                    place_fast(img, 0, ones_rows(kind, 128, j))
                    place_fast(img, 48 * 1024, ones_rows(kind, 256))
                    if which == 'A': img.t[:] = sf_image_c(pat, sf, 224); sfa, sfb = 384, 480
                    else: img.t[:] = sf_image_c(pat, sf, 0); sfa, sfb = 256, 448
                    cfg = sem_cfg(idesc, a_desc=DESC, b_desc=DESC, sfa_rel=sfa, sfb_rel=sfb)
                    tests.append(dict(kind=kind, which=which, sfid=sfid, j=j, pat=pat, N=N, sf=sf, form=k['form'], cfg=cfg, img=img,
                                      sfa=sfa, sfb=sfb, grp=(kind, which, sfid), name=f'{kind} SF{which} sf_id={sfid} blk{j} {pat}'))
print('tests', len(tests), file=sys.stderr)
cache = f'{OUT}_{"_".join(kinds)}.pkl'
if os.path.exists(cache): res = pickle.load(open(cache, 'rb'))
else:
    res = run_tests(tests, 'exp1_' + '_'.join(kinds), per_item=12, timeout=4.0)
    pickle.dump(res, open(cache, 'wb'))

def analyse(t, D):
    k = KIND[t['kind']]
    f = D[:, :t['N']].view(np.float32).astype(np.float64)
    dec = {}
    bad = 0
    for m in range(128):
        for n in range(t['N']):
            v = f[m, n] / k['blk']
            c = code_of(v, t['sf'])
            d = decode_code(c, t['pat'], t['sf']) if c is not None else ('raw', hex(int(D[m, n])))
            dec[(m, n)] = d
    if t['which'] == 'A':   # per row: unique over n
        per = {}
        for m in range(128):
            s = set(dec[(m, n)] for n in range(t['N']))
            per[m] = sorted(map(str, s)) if len(s) > 1 else (list(s)[0])
        return per
    per = {}
    for q in range(4):
        for n in range(t['N']):
            s = set(dec[(m, n)] for m in range(32 * q, 32 * q + 32))
            per[(q, n)] = sorted(map(str, s)) if len(s) > 1 else (list(s)[0])
    return per

summary = {}
for t, (st, D, T) in zip(tests, res):
    if st != 'ok':
        summary[t['name']] = dict(status=st, err=D); print(f"{t['name']:40s} {st} {str(D)[:160]}"); continue
    per = analyse(t, D)
    summary[t['name']] = dict(status='ok', per={str(kk): vv for kk, vv in per.items()})
    if t['which'] == 'A':
        show = [(m, per[m]) for m in (0, 1, 31, 32, 63, 64, 96, 127)]
    else:
        show = [((q, n), per[(q, n)]) for q, n in ((0, 0), (0, 1), (0, 31), (0, 32), (0, 127), (0, 128), (0, 255), (1, 0), (1, 33), (2, 0), (3, 255))]
    print(f"{t['name']:40s} {show}")
json.dump(summary, open(f'{OUT}_{"_".join(kinds)}_result.json', 'w'), indent=0, default=str)
