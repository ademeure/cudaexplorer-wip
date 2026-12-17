"""run_p14.py <batch> [--dry]: batch 'main' = C1 (cm stream/seq, 4 kernels), C2 (hand-off), M1 (maps .x4-.x128), M2 (references, col 272/510/511);
batch 'probe' = one risky alignment cell per item. Saves raw_<batch>.json (run_batch return incl. inlined volumes) and keys_<batch>.json."""
import sys, json, base64
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, '.')
from kbrun import run_batch, get_patched_cubin, gpu_spent
from p14cfg import *
batch = sys.argv[1]; dry = '--dry' in sys.argv
P = json.load(open(ART + '.patches.json'))['all']
cub, sha = P['ref'], P['sha']   # staged ref of the patched cubin (5.3 MB, over the per-item inline cap)
print('cubin ref', cub)
items, keys = [], []
if batch in ('main', 'all'):
    st = []
    for form in ('h_ts', 'h_ss'):
        for cps in ('c256', 'c32x4'):
            st.append((f'cm_{form}_{cps}', cm_rows(form, cps), ONE_BF16, ONE_BF16))
    items.append(cm_item(cub, st)); keys.append(dict(item='C1', steps=[(k, [m for _, m in rows]) for k, rows, _, _ in st]))
    hr = handoff_rows()
    items.append(cm_item(cub, [('cm_h_ts_c256', hr, TWO_BF16, ONE_BF16)], timeout=5.0, salvage=True))
    keys.append(dict(item='C2', steps=[('cm_h_ts_c256', [m for _, m in hr])], expect=handoff_expect([m for _, m in hr])))
    m1, m2 = MAP_CELLS[:32], MAP_CELLS[32:] + REF_CELLS   # <= 32 cubins (kernels) per item
    items.append(mv_item(cub, m1)); keys.append(dict(item='M1', cells=m1))
    items.append(mv_item(cub, m2)); keys.append(dict(item='M2', cells=m2))
if batch == 'probe2':
    for c in PROBES2:
        it = mv_item(cub, [c], timeout=3.0); it['salvage'] = {'outputs': [0], 'snapshots': 1, 'interval_s': 0.2}
        items.append(it); keys.append(dict(item='P', cells=[c]))
if batch in ('probe', 'all'):
    sel = PROBES if batch == 'all' or len(sys.argv) < 3 or sys.argv[2].startswith('--') else [PROBES[int(i)] for i in sys.argv[2].split(',')]
    for c in sel:
        it = mv_item(cub, [c], timeout=3.0); it['salvage'] = {'outputs': [0], 'snapshots': 1, 'interval_s': 0.2}
        items.append(it); keys.append(dict(item='P', cells=[c]))
tot = sum(len(json.dumps(i)) for i in items)
print(len(items), 'items, submit json bytes', tot, '| spent so far', gpu_spent())
json.dump(dict(batch=batch, sha=sha, patch=P, keys=keys), open(f'keys_{batch}.json', 'w'))
if dry: sys.exit(0)
raw = run_batch(items, gpu_type='B200', label='p14_' + batch, expect_traps=sum(1 for k in keys if k['item'] == 'P'))
json.dump(dict(batch=batch, sha=sha, patch=P, keys=keys, raw=raw), open(f'raw_{batch}.json', 'w'))
print('ok results' if raw.get('results') else 'NO RESULTS', [r.get('ok') for r in raw.get('results', [])], 'modal_wait_s', raw.get('modal_wait_s'), 'spent', gpu_spent())
if not raw.get('results'): print(json.dumps(raw)[:2000])
