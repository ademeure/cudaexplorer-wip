"""laws.py : E0580 MMA issue-cost laws applied mechanically to every measured cell (protocol 4b retrodiction).
Prints hits / misses (misses named) per law family and writes laws_retro.json. Predictors live here so they recompute as cells are added.
Units: cy = SM cycles per MMA instruction (1-CTA) or per 2-CTA instruction per SM pair (cg2), slope over the 2/4/8/16x16 ladder."""
import json, os, statistics
from collections import defaultdict
SCALED = {'qs', 'o2', 'o4'}
def base(form): return form.split('_')[0].replace('ws', '').replace('cg2', '')
def F(M): return {64: 23, 128: 39}[M]
def ts_dense(N, scaled):
    if scaled: return max(12, N / 2)
    return {8: 8, 16: 9}.get(N, N / 2)
def law_dense(o):
    f, M, N = o['form'], o['M'], o['N']; b = f.split('_')[0]; ts = f.endswith('_ts'); ws = 'ws' in b
    if ws:
        if ts: return (12 + N / 4) if M <= 64 else max(42, 10 + N / 2)
        return {32: 12 + N / 4, 64: 16 + N / 4}.get(M, max(48, 10 + N / 2))
    if ts: return ts_dense(N, b in SCALED)
    return max(F(M), (M + N) / 4, N / 2)
def law_sparse(o):
    f, M, N = o['form'], o['M'], o['N']; b = f.split('_')[0]; ts = f.endswith('_ts'); ws = 'ws' in b
    if ws: return {32: 12, 64: 16, 128: 32}[M] + N / 2
    if ts: return max(12, N / 2) if b in SCALED else {8: 9, 16: 10}.get(N, N / 2)
    return max(F(M), M / 4 + N / 2)
def law_coll(o):
    M, N, mod, f = o['M'], o['N'], o['mod'], o['form']
    if f.startswith('hws'):
        if mod == 'bkeep': return max(7 + M / 4, M * N / 256)
        return law_dense(o)
    if mod == 'akeep': return ts_dense(N, False)          # SS with A kept in the collector costs exactly TS
    return law_dense(o)                                    # plain, alast (A_REUSE without a prior A_KEEP) = no gain
def law_multi(o): return law_dense(o)                      # per-SM cost independent of the number of issuing warps
def law_cg2(o):
    M, N, ts = o['M'], o['N'], o['form'].endswith('_ts')
    if ts: return max(12, N / 2) if M == 256 else max(13, 10 + N / 8, N / 4)
    return max(39, 35 + N / 8, N / 2) if M == 256 else max(17 + N / 8, N / 4)
FAMILIES = [
 ('dense 1-CTA', ['res_bf16_ss.json', 'res_fmt_ss.json', 'res_fmt_ts.json', 'res_fmt_ws.json'], 'summ', 'cy', law_dense),
 ('sparse 1-CTA', ['res_sp_ss.json', 'res_sp_ts.json', 'res_sp_wsiso.json'], 'summ', 'cy', law_sparse),
 ('collector', ['res_mm2_coll.json'], None, 'cy_per_mma_SM', law_coll),
 ('multi-issuer', ['res_mm2_multi.json'], None, 'cy_per_mma_SM', law_multi),
 ('2-CTA', ['res_cg2.json'], 'summ', 'cy', law_cg2),
]
out = {}
for name, files, key, fld, law in FAMILIES:
    hits, misses, errs = 0, [], []
    for fn in files:
        if not os.path.exists(fn): continue
        d = json.load(open(fn)); d = d[key] if key else d
        for o in d:
            tag = (fn.replace('res_', '').replace('.json', ''), o.get('form'), o.get('kind'), o.get('mod'), o.get('nissue'), o.get('M'), o.get('N'))
            tag = tuple(x for x in tag if x is not None)
            o = dict(o); o.setdefault('form', 'h_ss')
            if 'error' in o: errs.append(tag); continue
            p = law(o); m = o[fld]
            if abs(m - p) < 0.01: hits += 1
            else: misses.append(dict(cell=tag, measured=m, predicted=p))
    out[name] = dict(hits=hits, misses=misses, errors=errs)
    print(f'== {name}: hits {hits}, misses {len(misses)}, error cells {len(errs)}')
    for x in misses: print('   MISS', x['cell'], 'meas', x['measured'], 'pred', x['predicted'])
json.dump(out, open('laws_retro.json', 'w'), indent=1)
