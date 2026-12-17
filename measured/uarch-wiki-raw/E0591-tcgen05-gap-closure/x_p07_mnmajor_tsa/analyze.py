"""analyze.py <tag>[,<tag2>...]: score every cell of plan.pkl against the law and every rival (exact bit matches out of 8192),
write result.json (per cell: status / error, match counts, best explanation) and verdicts.json."""
import sys, collections
sys.path.insert(0, '<scratch>/tc5/x_p07_mnmajor_tsa')
from p7lib import *
tags = (sys.argv[1] if len(sys.argv) > 1 else 'b1').split(',')
PLN = pickle.load(open(f'{X}/plan.pkl', 'rb'))
hw = {}
for t in tags:
    h = pickle.loads(zlib.decompress(open(f'{X}/{t}_hw.pkl.z', 'rb').read()))
    for k, v in h.items():
        if k not in hw or hw[k]['status'] != 'ok': hw[k] = dict(v, tag=t)
res = collections.OrderedDict()
for c in PLN['cells']:
    h = hw.get(c['name'])
    r = dict(kind=c['kind'], func=c['func'], cub=c['cub'], arm=c['arm'], ts=c['ts'], a=c['a'], b=c['b'], cfg=c['cfg'],
             item=c.get('item'), row=c.get('row'))
    if h is None: r['status'] = 'NOT-RUN'; res[c['name']] = r; continue
    r['status'] = h['status']; r['tag'] = h.get('tag')
    if h['status'] != 'ok': r['error'] = h.get('error'); r['envelope'] = h.get('envelope'); res[c['name']] = r; continue
    D = h['D']; r['T_cycles'] = list(map(int, h['T'][:2]))
    r['match'] = {k: int((D == v).sum()) for k, v in c['expect'].items()}
    r['n'] = int(D.size)
    best = max(r['match'], key=lambda k: r['match'][k])
    r['best'] = best if r['match'][best] == D.size else ('partial:' + best if r['match'][best] > 0 else 'none')
    vals, cnt = np.unique(D, return_counts=True)
    r['top_values'] = [(hex(int(v)), int(n)) for n, v in sorted(zip(cnt, vals), reverse=True)[:4]]
    res[c['name']] = r
json.dump(res, open(f'{X}/result.json', 'w'), indent=1, default=str)

# ---------------- summary table ----------------
def outcome(name):
    r = res.get(name)
    if r is None: return 'absent'
    if r['status'] != 'ok': return 'ERR ' + str(r.get('error'))[:90]
    return r['best'] + ' (law %d/%d)' % (r['match']['law'], r['n'])
for c in PLN['cells']: print(f"{c['name']:52s} {outcome(c['name'])}")
