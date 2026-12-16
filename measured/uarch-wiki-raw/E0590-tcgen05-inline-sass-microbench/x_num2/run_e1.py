"""run_e1.py: run all safe cases of cases.build() on tc5x_num2_1 (3 cfgs per item). Saves raw/e1_*.json, raw/e1_outs.pkl.z, e1_cases.pkl."""
import sys, pickle, zlib, json
sys.path.insert(0, '<scratch>/tc5/x_num2')
from n2lib import *
import cases as CS
cs = CS.build()
pickle.dump(cs, open(f'{X}/e1_cases.pkl', 'wb'))
items, groups = [], []
by = {}
for i, c in enumerate(cs): by.setdefault(c['func'], []).append(i)
for func, idx in by.items():
    for g0 in range(0, len(idx), 3):
        g = idx[g0:g0 + 3]
        imgs, dimgs, cfgs = [], [], []
        for j, ci in enumerate(g):
            c = cs[ci]
            imgs.append(make_img(c['A'], c['afmt'], c['B'], c['bfmt']))
            d = np.zeros((128, 256), np.uint32)
            if c['C'] is not None: d[:, :64] = np.asarray(c['C'], np.int64).astype(np.uint32)
            dimgs.append(d)
            cfgs.append(cfg(c['idesc'], c['mode'], ncols=64, sentinel=DINIT, img=j))
        items.append(item(func, cfgs, imgs, dimgs, timeout=5.0)); groups.append(g)
print('items', len(items), [len(g) for g in groups], file=sys.stderr)
res = run(items, 'e1', chunk=24)
out = {}
for g, r in zip(groups, res):
    for j, ci in enumerate(g):
        out[cs[ci]['name']] = (r[0], r[1][j][:, :64].copy() if r[0] == 'ok' else r[1], r[2])
pickle.dump(out, open(f'{X}/e1_hw.pkl', 'wb'))
for k, v in out.items(): print(k, v[0], '' if v[0] == 'ok' else v[1][:200])
