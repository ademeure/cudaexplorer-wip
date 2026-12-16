"""item 2: WS legality/cost (M=128 general N), hws_ts N=256, q/i ws at N 16/32/96, block-scaled TS at M=64, TS single_done N step 8.
All cfg-only on tc5_mma_all (patch 3). Risky cells one per item (timeout 4 s)."""
import sys, json, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sweep import *; from kinds import *
P = json.load(open('tc5_mma_all.patches.json'))['all']
cub, sha = get_patched_cubin('tc5_mma_all', 'mma_h_ss', P['patch_id'], P['sha'])
print('cubin b64 bytes', len(cub), file=sys.stderr)
safe, risky = [], []
def tag(c, t):
    form, fills, meta, row = c; meta = dict(meta); meta['grp'] = t; return form, fills, meta, row
# (a) .ws N legality / cost at M=128 (and M=32/64 for the law), bf16 SS
for M in (128, 64, 32):
    for N in (72, 80, 112, 144, 192, 224):
        risky.append(tag(cell('bf16', M, N, ws=True), 'ws_N'))
for N in (64, 128, 256): safe.append(tag(cell('bf16', 128, N, ws=True), 'ws_ref'))
# (b) hws_ts N=256 (and the new N at M=128)
for M in (32, 64, 128): risky.append(tag(cell('bf16', M, 256, ts=True, ws=True), 'hws_ts_256'))
for N in (80, 192): risky.append(tag(cell('bf16', 128, N, ts=True, ws=True), 'hws_ts_N'))
# (c) ws non-bf16 kinds at N 16/32/96
for k in ('e4m3', 's8'):
    for M in (32, 64, 128):
        for N in (16, 32, 96): risky.append(tag(cell(k, M, N, ws=True), 'ws_kind_N'))
# (d) block-scaled TS at M=64
for k in ('mxf8', 'mxf4', 'nvf4'):
    for N in (16, 64, 256): risky.append(tag(cell(k, 64, N, ts=True), 'bs_ts_M64'))
# (e) TS N step 8, M=128 (nvf4 M128 only); M=64 for bf16
for k in ('bf16', 'e4m3', 's8', 'nvf4'):
    for N in range(8, 257, 8):
        c = tag(cell(k, 128, N, ts=True), 'ts_step8')
        (safe if N % 16 == 0 else risky).append(c)
for N in range(8, 257, 8):
    safe.append(tag(cell('bf16', 64, N, ts=True), 'ts_step8_M64'))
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
    items.append(item(cub, 'mma_' + form, row, 1, list(fills), grid=148, timeout=4.0)); metas.append([(meta, row)])
print('items', len(items), 'cells', sum(len(m) for m in metas), file=sys.stderr)
per = max(1, int(30e6 // len(cub)))
per = min(per, 60)
summ = []
for b0 in range(0, len(items), per):
    raw = run_batch(items[b0:b0 + per], label='it2_%d' % b0)
    json.dump(raw, open(f'raw/raw_item2_{b0}.json', 'w'))
    if 'results' not in raw:
        print('BATCH FAILED', b0, json.dumps(raw)[:500], file=sys.stderr)
        for grp in metas[b0:b0 + per]:
            for meta, _ in grp:
                o = dict(meta); o['error'] = 'BATCH_FAILED'; summ.append(o)
        continue
    for grp, res in zip(metas[b0:b0 + per], raw.get('results', [])):
        rows = [r for _, r in grp]
        if not res.get('ok') or not res.get('outputs'):
            for meta, _ in grp:
                o = dict(meta); o['error'] = str(res.get('error'))[:200]; o['err_full'] = json.dumps(res.get('error_envelope') or res.get('error'))[:600]; summ.append(o)
            continue
        Dd = decode_res(u32s(fetch(res['outputs'][1])), len(rows), 148, rows)
        s = summarise([m for m, _ in grp], rows, Dd, 148)
        for o in s: o['gpu_uuid'] = (res.get('gpu') or {}).get('uuid')
        summ += s
    json.dump(dict(summ=summ, sha=sha, patch=P), open('res_item2.json', 'w'), indent=1)
json.dump(dict(summ=summ, sha=sha, patch=P), open('res_item2.json', 'w'), indent=1)
show(summ, keys=('grp', 'form', 'kind', 'M', 'N'))
