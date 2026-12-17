"""ana1.py: decode raw/batch1.json with cells1.json -> res1.json (per-cell region tags + timestamps)."""
import sys, json, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cwlib as L
from kbrun import fetch, u32s

def T(v): return tuple(v) if v else None

def regions_for(c):
    m = c['meta']; s0 = c['steps'][0]
    N = ((s0[2] >> 17) & 0x3f) * 8
    g = m['grp']
    if g in ('W1', 'W2', 'W3'):
        R = {'D1': (s0[8], N), 'D2': (s0[10], N)}
        if s0[12] != s0[8]: R['D3'] = (s0[12], N)
        return R
    if g == 'P':
        ds = s0[5]
        R = {'w0_D1': (s0[8], N), 'w0_D2': (s0[10], N)}
        if s0[12] != s0[8]: R['w0_D3'] = (s0[12], N)
        if ds: R.update({'w1_D1': (s0[8] + ds, N), 'w1_D2': (s0[10] + ds, N)})
        return R
    if g == 'B1':
        return {'fill': (0, 64), 'mid': (64, 64), 'reuse': (128, 64)}
    if g == 'Bb':
        return {f'c{c}': (c, 64) for c in (0, 64, 128, 256, 320)}
    if g == 'B2':
        R = {}
        for w in range(4): R[f'fill_w{w}'] = (64 * w, 64); R[f'reuse_w{w}'] = (256 + 64 * w, 64)
        return R
    raise KeyError(g)

def main(rawf='raw/batch1.json', cellf='cells1.json', outf='res1.json'):
    raw = json.load(open(rawf)); cells = json.load(open(cellf))
    if 'results' not in raw:
        print('NO RESULTS', json.dumps(raw)[:500]); return
    items = {}
    for i, res in enumerate(raw['results']):
        if not res.get('ok') or not res.get('outputs'):
            items[i] = ('ERR', str(res.get('error'))[:600]); continue
        try:
            D = np.array(u32s(fetch(res['outputs'][1])), dtype=np.uint32)
            Tm = np.array(u32s(fetch(res['outputs'][2])), dtype=np.uint32)
            items[i] = ('ok', D, Tm)
        except Exception as ex:
            items[i] = ('ERR', 'fetch ' + str(ex)[:300])
    out = []
    idx_in_item = {}
    for c in cells:
        it = c['item']; k = idx_in_item.get(it, 0); idx_in_item[it] = k + 1
        st = items.get(it, ('LOST', 'no result'))
        rec = dict(name=c['name'], item=it, meta=c['meta'])
        if st[0] != 'ok':
            rec['status'] = st[0]; rec['error'] = st[1]; out.append(rec); continue
        D, Tm = st[1], st[2]
        nw = L.out_words(c['mode'])
        Dc = D[c['off']: c['off'] + nw]
        rec['status'] = 'ok'
        rec['regions'] = {}
        for rn, (d, N) in regions_for(c).items():
            r = L.region(Dc, c['mode'], L.COMPACT_COLS, d, N)
            rec['regions'][rn] = dict(tags=r['tags'], nsent=r['nsent'], nbad=r['nbad'], nmap_ok=r['nmap_ok'], ntot=r['ntot'])
        tim = Tm[64 * k: 64 * k + 64].reshape(4, 4, 4)   # [step][warp][t0,t1,t2,tx]
        rec['tim'] = tim.tolist()
        out.append(rec)
    json.dump(out, open(outf, 'w'), indent=0)
    print('items', {i: v[0] for i, v in items.items()}, 'cells', len(out))
    return out

if __name__ == '__main__':
    main(*sys.argv[1:])
