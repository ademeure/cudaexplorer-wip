import sys, json; sys.path.insert(0, '.')
from sweep import *; from kinds import *
P = json.load(open('tc5_mma_all.patches.json'))['all']
cub, sha = get_patched_cubin('tc5_mma_all', 'mma_h_ss', P['patch_id'], P['sha'])
which = sys.argv[1]
safe, risky = [], []
NS64 = [8, 16, 24, 32, 48, 64, 96, 128, 192, 256]
NS128 = [16, 32, 48, 64, 96, 128, 192, 256]
if which == 'ss':
    for k in ['f16', 'tf32', 'e4m3', 's8', 'u8']:
        for M in (64, 128):
            for N in (NS64 if M == 64 else NS128): safe.append(cell(k, M, N))
    for k in ['e5m2', 'e2m3', 'e3m2', 'e2m1']:
        for M, N in [(64, 16), (128, 16), (128, 64), (128, 256)]: safe.append(cell(k, M, N))
    for k in ['mxf8', 'mxf4', 'nvf4']:
        for N in NS128: safe.append(cell(k, 128, N))
    for k in ['bf16', 'e4m3', 'mxf8', 'nvf4']: risky += [cell(k, 128, 8), cell(k, 128, 24), cell(k, 128, 40)]
    for k in ['mxf8', 'nvf4', 'mxf4']: risky += [cell(k, 64, 16), cell(k, 64, 64)]
elif which == 'ts':
    for k in ['bf16', 'e4m3', 's8', 'tf32']:
        for M in (64, 128):
            for N in (NS64 if M == 64 else NS128): safe.append(cell(k, M, N, ts=True))
    for k in ['mxf8', 'mxf4', 'nvf4']:
        for N in NS128: safe.append(cell(k, 128, N, ts=True))
    for k in ['bf16', 'nvf4']: risky += [cell(k, 128, 8, ts=True), cell(k, 128, 24, ts=True)]
elif which == 'ws':
    for k in ['bf16', 'e4m3', 's8']:
        for M in (32, 64, 128):
            for N in (64, 128, 256): safe.append(cell(k, M, N, ws=True))
    for k in ['bf16']:
        for M in (32, 64, 128): risky += [cell(k, M, 16, ws=True), cell(k, M, 32, ws=True), cell(k, M, 96, ws=True)]
    for M in (32, 64, 128): risky += [cell('bf16', M, 64, ts=True, ws=True), cell('bf16', M, 128, ts=True, ws=True)]
# group safe cells by (form, fills) into items of <=12; risky one per item
items, metas = [], []
from collections import OrderedDict
groups = OrderedDict()
for form, fills, meta, row in safe: groups.setdefault((form, fills), []).append((meta, row))
for (form, fills), cl in groups.items():
    for i in range(0, len(cl), 12):
        grp = cl[i:i + 12]
        items.append(item(cub, 'mma_' + form, [w for _, r in grp for w in r], len(grp), list(fills), grid=148, timeout=20.0))
        metas.append(grp)
for form, fills, meta, row in risky:
    items.append(item(cub, 'mma_' + form, row, 1, list(fills), grid=148, timeout=3.0)); metas.append([(meta, row)])
print('items', len(items), 'cells', sum(len(m) for m in metas), file=sys.stderr)
summ = []
for b0 in range(0, len(items), 60):
    raw = run_batch(items[b0:b0 + 60], label=which)
    json.dump(raw, open(f'raw_fmt_{which}_{b0}.json', 'w'))
    for grp, res in zip(metas[b0:b0 + 60], raw.get('results', [])):
        rows = [r for _, r in grp]
        if not res.get('ok') or not res.get('outputs'):
            for meta, _ in grp:
                o = dict(meta); o['error'] = str(res.get('error'))[:120]; summ.append(o)
            continue
        D = decode_res(u32s(fetch(res['outputs'][1])), len(rows), 148, rows)
        summ += summarise([m for m, _ in grp], rows, D, 148)
json.dump(dict(summ=summ, sha=sha), open(f'res_fmt_{which}.json', 'w'), indent=1)
show(summ, keys=('form', 'kind', 'M', 'N'))
