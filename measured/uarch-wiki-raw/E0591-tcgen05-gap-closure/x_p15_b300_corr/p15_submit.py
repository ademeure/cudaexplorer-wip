"""p15_submit.py: submit ALL package items (items.pkl, built by p15_items.py) in ONE B300 batch; save the raw return (volume outputs
inlined by run_batch) to raw/p15_all_0.json before any decoding."""
import sys, json, pickle, time
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, '.')
from kbrun import run_batch, gpu_spent
P = pickle.load(open('items.pkl', 'rb'))
t0 = time.time()
raw = run_batch(P['items'], gpu_type='B300', label='p15_all')
json.dump(raw, open('raw/p15_all_0.json', 'w'))
res = raw.get('results')
print('wall %.0f s, results %s, modal_wait_s %s, package gpu_spent %.1f' % (time.time() - t0, None if res is None else len(res), raw.get('modal_wait_s'), gpu_spent()))
if res is None: print('NO RESULTS', json.dumps(raw)[:1500])
else:
    for i, (r, (sec, meta)) in enumerate(zip(res, P['metas'])):
        print(i, sec, r.get('ok'), str(r.get('error'))[:140], (r.get('gpu') or {}).get('device_name'))
