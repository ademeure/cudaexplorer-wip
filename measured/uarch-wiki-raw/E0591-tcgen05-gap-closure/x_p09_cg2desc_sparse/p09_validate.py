# CPU validation of plan.pkl: (1) tag cells: simulate D from the images under the law -> decodes to exp; exp unique per (row, k);
# rival scores; (2) TS tags likewise; (3) sparse refs finite; per-item cfg sanity.
import sys, pickle
sys.path.insert(0, '<scratch>/tc5/x_p09_cg2desc_sparse')
from p09lib import *
from p09lib import _T
PLAN = pickle.load(open(HERE + '/plan.pkl', 'rb'))
HALF = 49152; NT = HALF // 2
out = []
for p in PLAN:
    for c in p['cells']:
        if c['kind'] == 'tag':
            exp = c['exp']; M, N = c['M'], c['N']
            ok_tags = bool((exp >= 0).all() and (exp < 2 * NT).all())
            # simulate: tag index -> code -> decode
            sim = dec_tag(_T[exp].astype(np.uint32) << 16)
            rt = bool(np.array_equal(sim, exp))
            k_ = 16
            if c['tagged'] == 'A': u = exp[:, :k_]; uniq = len(np.unique(u)) == u.size
            else: u = exp[:16, :]; uniq = len(np.unique(u)) == u.size
            riv = {k: int((v == exp).sum()) for k, v in c['rivals'].items()}
            out.append((p['id'], c['name'], ok_tags, rt, uniq, riv))
        elif c['kind'] == 'tstag':
            exp = c['exp']; ok = bool((exp >= 0).all() and (exp < 32768).all()); u = exp[:, :16]
            uniq = len(np.unique(u)) == u.size
            riv = {k: int((v == exp).sum()) for k, v in c['rivals'].items()}
            out.append((p['id'], c['name'], ok, True, uniq, riv))
        elif 'ref' in c:
            ref = c['ref']; fin = int(np.isfinite(ref).sum())
            riv = {k: (None if v is None else int((v == ref).sum())) for k, v in c['rivals'].items()}
            out.append((p['id'], c['name'], fin == ref.size, fin, ref.size, riv))
for o in out: print(o)
