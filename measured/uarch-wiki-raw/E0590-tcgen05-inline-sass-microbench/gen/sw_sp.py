"""sw_sp.py <probe|ss|ts|ws> : sparse (idesc bit 2) MMA throughput/latency on the tc5_mma_all kernels.
Sparse = same SASS as dense; idesc sparsity bit 2 set and the metadata TMEM address (UDV2.x) pointed at column 448.
Uniform fills make D independent of the metadata indices, so the dense expect values still hold (K/2 products of the sparse K)."""
import sys, json; sys.path.insert(0, '.')
from sweep import *; from kinds import *
P = json.load(open('tc5_mma_all.patches.json'))['all']
cub, sha = get_patched_cubin('tc5_mma_all', 'mma_h_ss', P['patch_id'], P['sha'])
which = sys.argv[1]
META = 256   # column 256 = fill_sf (0 for unscaled kinds -> code 0 = valid for every kind incl. tf32 halves); 448 (= fill_a) gave tf32 nibble 8 = invalid half pair (x_sparse Q4)
def spcell(kind, M, N, ts=False, ws=False, sp_id2=0, meta=META):
    form, fills, m, row = cell(kind, M, N, ts=ts, ws=ws)
    row = list(row); row[0] |= (1 << 2) | (sp_id2 & 3); row[11] = meta
    m = dict(m); m['sparse'] = 1; m['sp_id2'] = sp_id2
    return form, fills, m, row
NS64 = [8, 16, 32, 64, 128, 256]
NS128 = [16, 32, 64, 128, 256]
safe, risky = [], []
if which == 'probe':
    for k in ['bf16', 'tf32', 'e4m3', 's8', 'mxf8', 'mxf4', 'nvf4']:
        risky += [spcell(k, 128, 64)]
    risky += [spcell('bf16', 64, 64), spcell('bf16', 128, 64, ts=True), spcell('bf16', 128, 64, ws=True), spcell('nvf4', 128, 64, ts=True)]
elif which == 'ss':
    for k in ['bf16', 'tf32', 'e4m3', 's8']:
        for M in (64, 128):
            for N in (NS64 if M == 64 else NS128): safe.append(spcell(k, M, N))
    for k in ['e2m1', 'e5m2']:
        for M, N in [(64, 16), (128, 64), (128, 256)]: safe.append(spcell(k, M, N))
    for k in ['mxf8', 'mxf4', 'nvf4']:
        for N in NS128: safe.append(spcell(k, 128, N))
elif which == 'ts':
    for k in ['bf16', 'e4m3', 's8', 'tf32']:
        for M in (64, 128):
            for N in (NS64 if M == 64 else NS128): safe.append(spcell(k, M, N, ts=True))
    for k in ['mxf8', 'mxf4', 'nvf4']:
        for N in NS128: safe.append(spcell(k, 128, N, ts=True))
elif which in ("ws", "wsiso"):
    for k in ['bf16', 'e4m3', 's8']:
        for M in (32, 64, 128):
            for N in (64, 128, 256): (risky if which == 'wsiso' else safe).append(spcell(k, M, N, ws=True))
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
    items.append(item(cub, 'mma_' + form, row, 1, list(fills), grid=148, timeout=5.0)); metas.append([(meta, row)])
print('items', len(items), 'cells', sum(len(m) for m in metas), file=sys.stderr)
summ = []
for b0 in range(0, len(items), 60):
    raw = run_batch(items[b0:b0 + 60], label='sp-' + which)
    json.dump(raw, open(f'raw_sp_{which}_{b0}.json', 'w'))
    for grp, res in zip(metas[b0:b0 + 60], raw.get('results', [])):
        rows = [r for _, r in grp]
        if not res.get('ok') or not res.get('outputs'):
            for meta, _ in grp:
                o = dict(meta); o['error'] = str(res.get('error'))[:160]; summ.append(o)
            continue
        D = decode_res(u32s(fetch(res['outputs'][1])), len(rows), 148, rows)
        summ += summarise([m for m, _ in grp], rows, D, 148)
json.dump(dict(summ=summ, sha=sha), open(f'res_sp_{which}.json', 'w'), indent=1)
show(summ, keys=('form', 'kind', 'M', 'N'))
