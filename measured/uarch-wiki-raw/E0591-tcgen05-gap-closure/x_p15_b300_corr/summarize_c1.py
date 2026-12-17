"""summarize_c1.py: K=96 vs K=64 cta_group::2 tables (same-day B300, res_c1_cg2.json + res_c1_k64ref.json), the TS law check against the
E0589 §6.3 1-CTA K=96 TS law max(F, N/2) (F nvf4 18 / mxf4 14; K=64 cg2 floor 12), and the B200 x_cg2b (earlier run) comparison."""
import json
X = '<scratch>/tc5/x_cg2b/'
a = [o for o in json.load(open('res_c1_cg2.json'))['cells'] if 'error' not in o]
b = json.load(open('res_c1_k64ref.json'))['cells']
def key(o): return (o['form'], o['kind'], o['M'], o['N'])
k96 = {key(o): o for o in a if o.get('k96') and o['M'] == 256}
k64 = {key(o): o for o in b}
for o in a:
    if not o.get('k96') and o['M'] == 128: k64[key(o)] = o
rows = []
for kk, o in sorted(k96.items()):
    r = k64.get(kk)
    row = dict(form=kk[0], kind=kk[1], M=kk[2], N=kk[3], cy_k96=o['cy'], cy_k64=r and r['cy'], single_k96=o['short_done_med'][0],
               single_k64=r and r['short_done_med'][0], d_single=r and o['short_done_med'][0] - r['short_done_med'][0],
               peer_single_k96=o['short_done_r1_med'], rungs_k96=o['rung_done_med'], rungs_k64=r and r['rung_done_med'], ladder=o['ladder_mma'])
    if 'ts' in kk[0]:
        F = 18 if kk[1] == 'nvf4' else 14
        row['law_ts_k96'] = max(F, kk[3] / 2); row['law_hit'] = abs(o['cy'] - row['law_ts_k96']) < 0.5
        row['law_ts_k64'] = max(12, kk[3] / 2); row['law_k64_hit'] = r is not None and abs(r['cy'] - row['law_ts_k64']) < 0.5
    rows.append(row)
    print(row['form'], row['kind'], 'N', row['N'], 'cy96', row['cy_k96'], 'cy64', row['cy_k64'], 'single96', row['single_k96'], 'single64', row['single_k64'],
          'd', row['d_single'], 'law', row.get('law_ts_k96'), row.get('law_hit'))
# B200 earlier-run comparison (x_cg2b, sm_100a build of the same generator)
B = []
for fn in ('res_grid.json', 'res_ts4.json'):
    d = json.load(open(X + fn)); L = d if isinstance(d, list) else d.get('summ') or d.get('cells') or list(d.values())[0]
    B += [o for o in L if isinstance(o, dict) and o.get('kind') in ('nvf4', 'mxf4') and not o.get('mode') and not o.get('sparse') and 'cy' in o]
Bk = {}
for o in B: Bk.setdefault(key(o), o)
cmp_ = []
for kk, o in sorted(k64.items()):
    r = Bk.get(kk)
    if not r: continue
    same = dict(cy=abs(o['cy'] - r['cy']) < 1e-3, single=o['short_done_med'] == r['short_done_med'], rungs=o['rung_done_med'] == r['rung_done_med'])
    cmp_.append(dict(form=kk[0], kind=kk[1], M=kk[2], N=kk[3], b300=dict(cy=o['cy'], single=o['short_done_med'], rungs=o['rung_done_med']),
                     b200=dict(cy=r['cy'], single=r['short_done_med'], rungs=r['rung_done_med'], file='x_cg2b/' + ('res_grid.json' if r in json.load(open(X + 'res_grid.json')).get('summ', []) else 'res_grid.json|res_ts4.json')), same=same))
n_all = sum(all(c['same'].values()) for c in cmp_)
print('B300 K=64 vs B200 x_cg2b cells compared:', len(cmp_), 'all fields equal:', n_all, [ (c['form'], c['kind'], c['M'], c['N'], c['same']) for c in cmp_ if not all(c['same'].values())])
json.dump(dict(k96_vs_k64=rows, b300_vs_b200_k64=cmp_, n_equal=n_all, sources=['res_c1_cg2.json', 'res_c1_k64ref.json', 'x_cg2b/res_grid.json', 'x_cg2b/res_ts4.json']),
          open('res_c1_summary.json', 'w'), indent=1)
