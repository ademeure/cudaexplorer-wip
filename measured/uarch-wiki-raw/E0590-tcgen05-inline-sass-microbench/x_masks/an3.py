# an3: summarise exp3_outs.pkl -> exp3_result.json: per test, per D region (cols 0/64/128): set of A variant v, B variant w, column offset
import sys, json, pickle
sys.path.insert(0, '<scratch>/tc5/x_masks')
from mlib import *
d = pickle.load(open(sys.argv[1] if len(sys.argv) > 1 else 'exp3_outs.pkl', 'rb'))
T = {t['name']: t for t in d['T']}
out = {}
def region(D, c0, c1):
    sub = D[:, c0:c1]
    ok, m, n, v, w = decode(sub)
    sent = sub == SENT
    ok = ok & ~sent
    r = dict()
    r['sentinel_cells'] = int(sent.sum()); r['bad_cells'] = int((~ok & ~sent).sum())
    if ok.any():
        r['v'] = sorted(set(int(x) for x in v[ok])); r['w'] = sorted(set(int(x) for x in w[ok]))
        cols = np.arange(c1 - c0)[None, :].repeat(128, 0)
        r['n_minus_col'] = sorted(set(int(x) for x in (n - cols)[ok]))
        r['m_eq_lane'] = bool((m[ok] == np.arange(128)[:, None].repeat(c1 - c0, 1)[ok]).all())
    if r['bad_cells']:
        bad = sub[~ok & ~sent]
        r['bad_examples'] = ['%08x' % x for x in bad[:4]]
    return r
for (name, rep), (st, D, tim) in sorted(d['res'].items()):
    t = T[name]
    key = f'{name}#{rep}'
    if st != 'ok':
        out[key] = dict(status=st, error=D, note=t['note']); continue
    o = dict(status='ok', note=t['note'], tim=tim)
    for k, (c0, c1) in enumerate(((0, 64), (64, 128), (128, 192), (192, 256))):
        o[f'D{k + 1}'] = region(D, c0, c1)
    out[key] = o
json.dump(out, open(sys.argv[2] if len(sys.argv) > 2 else 'exp3_result.json', 'w'), indent=1)
def brief(r):
    if r.get('sentinel_cells') == 128 * 64: return '-'
    s = f"v{r.get('v')} w{r.get('w')} dn{r.get('n_minus_col')}"
    if r.get('sentinel_cells'): s += f" sent{r['sentinel_cells']}"
    if r.get('bad_cells'): s += f" bad{r['bad_cells']}:{r.get('bad_examples')}"
    return s
for k, o in out.items():
    if o['status'] != 'ok': print(f'{k:34s} {o["status"]} {o["error"][-60:]}'); continue
    print(f'{k:34s} D1 {brief(o["D1"])} | D2 {brief(o["D2"])} | D3 {brief(o["D3"])} | D4 {brief(o["D4"])}')
