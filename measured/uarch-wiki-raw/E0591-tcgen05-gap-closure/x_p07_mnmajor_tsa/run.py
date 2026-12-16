"""run.py <tag>: submit every item of plan.py in ONE batch (B200), save the raw return (outputs inlined) to raw/<tag>.json,
per-item status + per-cell D [128,64] to <tag>_hw.pkl.z. Run with cwd = the package dir (GPU ledger)."""
import sys
sys.path.insert(0, '<scratch>/tc5/x_p07_mnmajor_tsa')
import plan as PL
from p7lib import *
tag = sys.argv[1] if len(sys.argv) > 1 else 'b1'
sel = [int(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else list(range(len(PL.items)))
items = [PL.items[i] for i in sel]
print('submitting', len(items), 'items; package GPU so far', gpu_spent(), file=sys.stderr)
r = run_batch(items, gpu_type='B200', label=f'p07_{tag}', expect_traps=int(os.environ.get('P07_TRAPS', '3')))
json.dump(r, open(f'{X}/raw/{tag}.json', 'w'), default=str)
rr = r.get('results')
if rr is None or len(rr) != len(items):
    print('BATCH INCOMPLETE', json.dumps({k: v for k, v in r.items() if k != 'results'}, default=str)[:800], file=sys.stderr)
    rr = list(rr or []) + [{'ok': False, 'error': 'missing result'}] * (len(items) - len(rr or []))
hw = {}
for i, x in zip(sel, rr):
    m = PL.meta[i]
    if not x.get('ok') or not x.get('outputs'):
        st = dict(status='ERR', error=str(x.get('error'))[:600], envelope=str(x.get('error_envelope'))[:1200])
        for nm in m['cells']: hw[nm] = st
        print(m['label'], 'ERR', st['error'][:200], st['envelope'][:300]); continue
    Dall = np.array(u32s(fetch(x['outputs'][1])), dtype=np.uint32).reshape(m['ncfg'], 128, 256)
    T = u32s(fetch(x['outputs'][2]))
    for j, nm in enumerate(m['cells']):
        hw[nm] = dict(status='ok', D=Dall[j][:, :64].copy(), T=T[3 * j:3 * j + 3], item=i)
    print(m['label'], 'ok', m['ncfg'])
open(f'{X}/{tag}_hw.pkl.z', 'wb').write(zlib.compress(pickle.dumps(hw), 6))
print('package GPU total', gpu_spent(), file=sys.stderr)
