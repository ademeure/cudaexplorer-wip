"""anal_k96.py: K=96 vs K=64 FP4 MMA on B300 (res_k96_B300.json, res_k64_B300.json) + B200 K=64 reference
($SP/tc5/gen/res_fmt_ss.json / res_fmt_ts.json). Laws + mechanical retrodiction (hits/misses named) -> k96_analysis.json, k96_table.md"""
import json
SP = '<scratch>'
k96 = json.load(open('res_k96_B300.json'))['summ']; k64 = json.load(open('res_k64_B300.json'))['summ']
b200 = [o for f in ('res_fmt_ss.json', 'res_fmt_ts.json') for o in json.load(open(SP + '/tc5/gen/' + f))['summ']
        if o.get('kind') in ('nvf4', 'mxf4') and o.get('M') == 128 and 'error' not in o]
B2 = {(o['form'], o['N']): o for o in b200}
def key(o): return (o['form'], o['N'])
K96 = {key(o): o for o in k96 if 'error' not in o}; K64 = {key(o): o for o in k64 if 'error' not in o}
NS = sorted({o['N'] for o in k96})
FORMS = ['o4_ss', 'o2_ss', 'o4_ts', 'o2_ts']
# laws
FLOOR = {('ss', 96, 'nvf4'): 59, ('ss', 96, 'mxf4'): 55, ('ts', 96, 'nvf4'): 18, ('ts', 96, 'mxf4'): 14,
         ('ss', 64, 'nvf4'): 39, ('ss', 64, 'mxf4'): 39, ('ts', 64, 'nvf4'): 12, ('ts', 64, 'mxf4'): 12}
def law_cy(form, kind, K, N):
    ts = form.endswith('_ts'); f = FLOOR[('ts' if ts else 'ss', K, kind)]
    smem = (0 if ts else 128 * K / 2) + N * K / 2      # operand bytes read from smem per MMA (fp4: K/2 bytes per row)
    return max(f, smem / 128.0, N / 2)
def law_single(form, kind, K, N):
    ts = form.endswith('_ts')
    return (None)
res = dict(cells=[], misses=[], hits=0)
for K, D in ((96, K96), (64, K64), ('64_B200', B2)):
    Kn = 96 if K == 96 else 64
    for (form, N), o in sorted(D.items()):
        if form not in FORMS: continue
        pred = law_cy(form, o['kind'], Kn, N)
        hit = abs(pred - o['cy']) < 0.01
        res['hits'] += hit
        if not hit: res['misses'].append(dict(K=K, form=form, kind=o['kind'], N=N, cy=o['cy'], pred=pred))
        res['cells'].append(dict(K=K, form=form, kind=o['kind'], N=N, cy=o['cy'], pred=pred, single=o['single_done'],
                                 ladder_mma=o.get('ladder_mma'), rung_done_med=o.get('rung_done_med'), bad=o['bad'],
                                 v0=o['v0'], MAC_per_cy=128 * N * Kn / o['cy']))
res['n'] = len(res['cells'])
# single-MMA latency: fit single - N/2 per (form, K)
lat = {}
for c in res['cells']:
    lat.setdefault((c['K'], c['form']), []).append((c['N'], c['single'] - c['N'] / 2))
res['single_minus_halfN'] = {f'{k[0]}|{k[1]}': v for k, v in lat.items()}
json.dump(res, open('k96_analysis.json', 'w'), indent=1)
print('law cy = max(F, smem_bytes/128, N/2): hits', res['hits'], 'of', res['n'], 'misses', res['misses'])
for k, v in lat.items(): print('single - N/2', k, v)
# table
L = ['| form | N | K=96 B300 cy | K=64 B300 cy | K=64 B200 cy | K=96 single | K=64 single B300 | K=64 single B200 | MAC/cy K=96 | MAC/cy K=64 | K96/K64 MAC rate | K=96 rung_done_med (32/64/128/256 MMAs) |',
     '|---|---|---|---|---|---|---|---|---|---|---|---|']
for form in FORMS:
    for N in NS:
        a, b, c = K96.get((form, N)), K64.get((form, N)), B2.get((form, N))
        if not a: continue
        m96 = 128 * N * 96 / a['cy']; m64 = 128 * N * 64 / b['cy'] if b else None
        L.append(f"| {form} ({a['kind']}) | {N} | {a['cy']:g} | {b['cy'] if b else '—':g} | {c['cy'] if c else '—'} | {a['single_done']:g} | {b['single_done'] if b else '—':g} | "
                 f"{c['single_done'] if c else '—'} | {m96:.0f} | {m64:.0f} | {m96 / m64:.3f} | {a['rung_done_med']} |")
open('k96_table.md', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
