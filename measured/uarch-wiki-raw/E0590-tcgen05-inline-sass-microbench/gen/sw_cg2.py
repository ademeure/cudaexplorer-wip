import sys, json; sys.path.insert(0, '.')
from sweep import *; from kinds import *
P = json.load(open('tc5_cg2.patches.json'))['all']
cub = get_patched_cubin('tc5_cg2', 'cg2_h_ss', P['patch_id'], P['sha'])[0]
NS = [16, 32, 48, 64, 96, 128, 192, 256]
safe, risky = [], []
def c2(kind, M, N, ts=False):
    base, idf, fill, fsf, exp, isint, bs = KINDS[kind]
    form = base + ('_ts' if ts else '_ss')
    row = cfg(idf(M, N), expect=exp, expect_int=isint, check_col=N - 1, meta_rel=3)
    return form, (fill, fill, fsf), dict(kind=kind, M=M, N=N, form='cg2_' + form), row
for kind in ('bf16', 'e4m3', 's8', 'mxf8', 'mxf4', 'nvf4'):
    for M in (128, 256):
        for N in NS: safe.append(c2(kind, M, N))
for kind in ('bf16', 'nvf4'):
    for M in (128, 256):
        for N in NS: (safe if N >= 32 else risky).append(c2(kind, M, N, ts=True))
for kind in ('bf16', 'nvf4'):
    risky += [c2(kind, 128, 8), c2(kind, 256, 8), c2(kind, 64, 64), c2(kind, 128, 24), c2(kind, 256, 24)]
from collections import OrderedDict
groups = OrderedDict()
for form, fills, meta, row in safe: groups.setdefault((form, fills), []).append((meta, row))
items, metas = [], []
for (form, fills), cl in groups.items():
    for i in range(0, len(cl), 8):
        grp = cl[i:i + 8]
        items.append(item(cub, 'cg2_' + form, [w for _, r in grp for w in r], len(grp), list(fills), grid=148, timeout=20.0,
                          res_words=64 * len(grp) * 74, dump_words=4 * len(grp)))
        metas.append(grp)
for form, fills, meta, row in risky:
    items.append(item(cub, 'cg2_' + form, row, 1, list(fills), grid=148, timeout=4.0, res_words=64 * 74, dump_words=4)); metas.append([(meta, row)])
print('items', len(items), file=sys.stderr)
summ = []
for b0 in range(0, len(items), 48):
    raw = run_batch(items[b0:b0 + 48], label='cg2')
    json.dump(raw, open(f'raw_cg2_{b0}.json', 'w'))
    for grp, res in zip(metas[b0:b0 + 48], raw.get('results', [])):
        rows = [r for _, r in grp]
        if not res.get('ok') or not res.get('outputs'):
            for meta, _ in grp: o = dict(meta); o['error'] = str(res.get('error'))[:150]; summ.append(o)
            continue
        D = decode_res(u32s(fetch(res['outputs'][1])), len(rows), 74, rows)
        dmp = u32s(fetch(res['outputs'][2]))
        s = summarise([m for m, _ in grp], rows, D, 74)
        for i, o in enumerate(s):
            o['nmma'] = D[i][0]['bad']    # R[60] = nmma in this kernel
            o['rank_vals'] = [dmp[(i * 2 + k) * 2: (i * 2 + k) * 2 + 2] for k in range(2)]
        summ += s
json.dump(dict(summ=summ, sha=P['sha']), open('res_cg2.json', 'w'), indent=1)
for o in summ:
    if 'error' in o: print(o['form'], o['kind'], o['M'], o['N'], 'ERROR', o['error'][:90]); continue
    print(f"{o['form']:10s} {o['kind']:5s} M={o['M']:3d} N={o['N']:3d} cy {o['cy']:8.3f} [{o['cy_min']:.2f},{o['cy_max']:.2f}] iss {o['issue_cy']:7.3f} single {o['single_done']} nmma {o['nmma']} vals {o['rank_vals']}")
