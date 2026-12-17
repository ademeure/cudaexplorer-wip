"""run_p8.py: build every p08 cell (p8cases: tc5x_num2_1; p8bs: tc5_sem), validate on CPU (layout round trip, law predictions,
discriminating counts), assemble ONE batch (risky cells one per item, 4-s timeout), submit, save raw + per-case dumps.
Usage: python3 run_p8.py [--dry]"""
import sys, os, json, pickle, zlib, time
X = '<scratch>/tc5/x_p08_numerics'
sys.path.insert(0, X); os.chdir(X)
from p8lib import *
import p8cases, p8bs
from multiprocessing import Pool
from kbrun import run_batch, fetch, u32s, gpu_spent

def build_img(c):
    img = Img()
    la = put(img.s, 0, c['lay'][0], c['lay'][1], c['A'], c['afmt'])
    lb = put(img.s, 48 * 1024, c['lay'][2], c['lay'][3], c['B'], c['bfmt'])
    assert la[2] <= 48 * 1024 and 48 * 1024 + lb[2] <= 96 * 1024, (c['name'], la, lb)
    # round trip (layout validation)
    if c['afmt'] not in ('u8', 's8') or True:
        A2 = read_codes(img.s, 0, c['lay'][0], c['lay'][1], c['A'].shape[0], c['A'].shape[1], c['afmt'])
        B2 = read_codes(img.s, 48 * 1024, c['lay'][2], c['lay'][3], c['B'].shape[0], c['B'].shape[1], c['bfmt'])
        assert (A2 == c['A']).all() and (B2 == c['B']).all(), c['name']
    return img, la, lb

def cfg_of(c, la, lb, j):
    w = cfg(c['idesc'], c['mode'], ncols=256, sentinel=DINIT if c['mode'] == 1 else SENT, img=j)
    w[2], w[3] = sdesc(la[0], la[1], swizzle=c['lay'][1]); w[5], w[6] = sdesc(lb[0], lb[1], swizzle=c['lay'][3])
    return w

def dimg_of(c):
    return np.zeros((128, 256), np.uint32) if c['C'] is None else c['C']

def predict_law(c, **over):
    A, B = c['A'], c['B']
    if c['neg'][0]: A = flip(A, c['afmt'])
    if c['neg'][1]: B = flip(B, c['bfmt'])
    kw = law_kw(c['afmt'], c['bfmt'], c['f16acc'], **over)
    Cmn = None if c['C'] is None else c['C'][[lane_of_row(c['M'], m) for m in range(c['M'])], :c['N']]
    return model(A, B, Cmn, kw)

def _pred(args):
    c, over = args
    return predict_law(c, **over)

if __name__ == '__main__':
    dry = '--dry' in sys.argv
    cs = p8cases.build()
    bt = p8bs.tests()
    print('num2 cases', len(cs), 'bs tests', len(bt))
    imgs = {}
    for c in cs:
        imgs[c['name']] = build_img(c)
    print('layouts round-trip OK')
    # law predictions + exact-sum alternative (commit-rate denominators), CPU, before submit
    safe = [c for c in cs if not c['risky']]
    t = time.time()
    with Pool(4) as p:
        law = p.map(_pred, [(c, {}) for c in safe])
        ex = p.map(_pred, [(c, dict(F=10 ** 6, xmin=None)) for c in safe])
    print('predictions', time.time() - t, 's')
    pre = {}
    for c, L, E in zip(safe, law, ex):
        d = int((L != E).sum()); pre[c['name']] = dict(cells=int(L.size), law_vs_exact_discriminating=d)
        print(f"  {c['name']:34s} cells {L.size:6d} discriminating(law!=exact) {d}")
    pickle.dump(dict(law={c['name']: L for c, L in zip(safe, law)}, exact={c['name']: E for c, E in zip(safe, ex)}),
                open(f'{X}/pred_pre.pkl', 'wb'))
    # bs predictions
    bsp = {}
    for var in p8bs.VARS:
        P = {k: p8bs.predict(var, **kw) for k, kw in p8bs.MODELS.items()}
        bsp[var] = P
        L = P['law_sumfloor_F35']
        print('  nvf4', var, {k: int((v != L).sum()) for k, v in P.items()})
    pickle.dump(bsp, open(f'{X}/bs_pred.pkl', 'wb'))
    # ---- items ----
    items, meta = [], []
    groups = {}
    for c in cs:
        key = (c['item'], c['func']) if not c['risky'] else (c['name'],)
        groups.setdefault(key, []).append(c)
    for key, g in groups.items():
        for g0 in range(0, len(g), 6):
            part = g[g0:g0 + 6]
            ims, cfgs, dms = [], [], []
            for j, c in enumerate(part):
                img, la, lb = imgs[c['name']]
                ims.append(img); cfgs.append(cfg_of(c, la, lb, j)); dms.append(dimg_of(c))
            items.append(item(part[0]['func'], cfgs, ims, dms, timeout=4.0 if part[0]['risky'] else 6.0))
            meta.append(dict(kind='num2', names=[c['name'] for c in part]))
    bsg = [[t for t in bt if t['name'].startswith('nvf4_lawO')]] + [[t] for t in bt if not t['name'].startswith('nvf4_lawO')]
    for g in bsg:
        items.append(p8bs.sem_item(g[0]['form'], [x['cfg'][:15] + [i] for i, x in enumerate(g)], [x['img'] for x in g],
                                                  timeout=4.0))
        meta.append(dict(kind='bs', names=[x['name'] for x in g]))
    sz = len(json.dumps(items))
    print('items', len(items), 'payload MB', sz / 1e6, [len(m['names']) for m in meta])
    json.dump(meta, open(f'{X}/batch1_meta.json', 'w'), indent=1)
    pickle.dump(dict(cases=cs, bs=[{k: v for k, v in t.items() if k != 'img'} for t in bt]), open(f'{X}/cases.pkl', 'wb'))
    json.dump(pre, open(f'{X}/pre_validation.json', 'w'), indent=1)
    if dry: sys.exit(0)
    assert sz < 38e6
    r = run_batch(items, label='p08_batch1')
    json.dump(r, open(f'{X}/raw/batch1.json', 'w'), default=str)
    print('GPU spent', gpu_spent())
    rr = r.get('results')
    if rr is None:
        print('BATCH FAILED', json.dumps(r, default=str)[:1500]); sys.exit(1)
    hw = {}
    for m, it, x in zip(meta, items, rr):
        n = len(m['names'])
        if not x.get('ok') or not x.get('outputs'):
            err = str(x.get('error'))[:400] + ' | ' + str(x.get('error_envelope'))[:600]
            for nm in m['names']: hw[nm] = ('ERR', err, None)
            continue
        D = np.array(u32s(fetch(x['outputs'][1])), dtype=np.uint32).reshape(n, 128, 256)
        T = u32s(fetch(x['outputs'][2]))
        for i, nm in enumerate(m['names']): hw[nm] = ('ok', D[i].copy(), T[3 * i:3 * i + 3])
    pickle.dump(hw, open(f'{X}/hw_batch1.pkl', 'wb'))
    for k, v in hw.items(): print(k, v[0], '' if v[0] == 'ok' else v[1][:300])
