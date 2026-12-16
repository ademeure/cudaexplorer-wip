"""compare_b300_b200.py: law "B300 (sm_103a) = B200 (sm_100a) in SM cycles" scored over every paired cell of this directory.
Output compare_b300_b200.json: per category hits / misses (named)."""
import json
SP = '<scratch>'
out = {}
def score(cat, pairs, fields):
    hits, misses = 0, []
    for name, a, b in pairs:
        for f in fields:
            if a.get(f) == b.get(f): hits += 1
            else: misses.append(dict(cell=name, field=f, B300=a.get(f), B200=b.get(f)))
    out[cat] = dict(compared=hits + len(misses), hits=hits, misses=misses)
# 1 validation MMA cells (same day)
a = json.load(open('res_val_B300.json'))['summ']; b = json.load(open('res_val_B200.json'))['summ']
score('mma_val_sameday', [(f"{x['form']} {x['kind']} M{x['M']} N{x['N']}", x, y) for x, y in zip(a, b)],
      ('cy', 'cy_min', 'cy_max', 'single_done', 'single_min', 'icpt', 'rung_done_med', 'bad', 'v0'))
# 2 FP4 K=64 ladder vs the E0580 B200 run
b2 = {(o['form'], o['N']): o for f in ('res_fmt_ss.json', 'res_fmt_ts.json') for o in json.load(open(SP + '/tc5/gen/' + f))['summ']
      if o.get('kind') in ('nvf4', 'mxf4') and o.get('M') == 128 and 'error' not in o}
a = json.load(open('res_k64_B300.json'))['summ']
score('fp4_k64_vs_E0580_B200', [(f"{x['form']} N{x['N']}", x, b2[(x['form'], x['N'])]) for x in a if (x['form'], x['N']) in b2],
      ('cy', 'single_done', 'icpt', 'rung_done_med', 'bad'))
# 3 TMEM 32x32b same day
a = json.load(open('res_tm_B300.json'))['rows']; b = json.load(open('res_tm_B200.json'))['rows']
score('tmem_32x32b_sameday', [(f"x{x['num']} nw{x['nw']}", x, y) for x, y in zip(a, b)], ('ld_lat', 'ld_cy_per_op', 'st_lat', 'st_cy_per_op'))
# 4 UTCCP same day
a = json.load(open('res_cp_B300.json'))['rows']; b = json.load(open('res_cp_B200.json'))['rows']
score('utccp_sameday', [(x['shape'], x, y) for x, y in zip(a, b)], ('cy_per_copy', 'single_done', 'rung_done_cta0', 'sample', 'lanes', 'cols'))
# 5 R2UR forwarding same day
a = json.load(open('rl_hmma_B300.json'))['res']; b = json.load(open('rl_hmma_B200.json'))['res']
def tag(v):
    st, w, g = v
    if st != 'ok' or not w: return st
    return ('OLD' if w[1] != 0x7fc0dead else '') + ('NEW' if w[2] != 0x7fc0dead else '')
score('r2ur_fwd_sameday', [(k, {'t': tag(a[k])}, {'t': tag(b[k])}) for k in a], ('t',))
json.dump(out, open('compare_b300_b200.json', 'w'), indent=1)
for k, v in out.items(): print(k, 'compared', v['compared'], 'hits', v['hits'], 'misses', [(m['cell'], m['field'], m['B300'], m['B200']) for m in v['misses']])
