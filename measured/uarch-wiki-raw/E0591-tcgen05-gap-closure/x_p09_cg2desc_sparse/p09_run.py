# p09_run.py: submit the whole package plan (plan.pkl, 35 items) as ONE KernelBox batch on B200; save the raw return (outputs inlined).
import sys, pickle, json, os
sys.path.insert(0, '<scratch>/tc5/x_p09_cg2desc_sparse')
from p09lib import *
import kbrun
assert os.path.exists('gpu_budget_s'), 'run with cwd = package dir'
PLAN = pickle.load(open(HERE + '/plan.pkl', 'rb'))
only = sys.argv[1].split(',') if len(sys.argv) > 1 else None
sel = [p for p in PLAN if only is None or p['id'] in only]
items = [item(p['func'], p['cfgs'], p['imgs'], p['timeout']) for p in sel]
print('items', len(items), 'payload MB', round(len(json.dumps(items)) / 1e6, 2), 'spent before', kbrun.gpu_spent(), flush=True)
tag = sys.argv[2] if len(sys.argv) > 2 else 'batch1'
r = kbrun.run_batch(items, gpu_type='B200', label='p09_' + tag)
r['_item_ids'] = [p['id'] for p in sel]
json.dump(r, open(f'raw/p09_{tag}.json', 'w'))
print('keys', list(r.keys())[:20])
print('results', len(r.get('results', []) or []), 'modal_wait_s', r.get('modal_wait_s'), 'spent after', kbrun.gpu_spent())
for pid, x in zip(r['_item_ids'], r.get('results', []) or []):
    print(pid, x.get('ok'), str(x.get('error'))[:200])
