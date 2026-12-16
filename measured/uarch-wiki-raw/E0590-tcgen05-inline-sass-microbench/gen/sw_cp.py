import sys, json, statistics, base64, zlib; sys.path.insert(0, '../../mcp'); sys.path.insert(0, '.')
import numpy as np
from kbrun import *; from cfglib import *
from gen_cp import SHAPES
from sweep import lsq
P = json.load(open('tc5_cp.patches.json'))['all']
cub = get_patched_cubin('tc5_cp', 'cp_128x256b', P['patch_id'], P['sha'])[0]
img = np.array([0xA0000000 | i for i in range(24 * 1024)], dtype='<u4')
SENT = 0x7fc0dead
def seedb(b): return {'data_b64': base64.b64encode(zlib.compress(b)).decode(), 'encoding': 'zlib+b64'}
items, keys = [], []
for sh in SHAPES:
    for (lbo, sbo) in ((128, 256), (2048, 128)):
        lo, hi = sdesc(lbo, sbo)
        rowc = [lo, hi, 1024, 0, sum(x << (8 * i) for i, x in enumerate((1, 2, 4, 8))), 3, 256, SENT, 1] + [0] * 7
        outs = [{'spec': 'uint32;n=16', 'seed': seed_u32(rowc), 'role': 'input', 'return': {'mode': 'none'}},
                {'spec': 'uint32;n=%d' % (64 * 148), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}},
                {'spec': 'uint32;n=%d' % (128 * 256), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}},
                {'spec': 'uint32;n=%d' % len(img), 'seed': seedb(img.tobytes()), 'role': 'input', 'return': {'mode': 'none'}}]
        params = [{'ptr': 'output', 'idx': 0}, {'scalar': 'uint32', 'value': 1}, {'ptr': 'output', 'idx': 1}, {'ptr': 'output', 'idx': 2}, {'ptr': 'output', 'idx': 3}]
        items.append({'cubins': [cub], 'func_names': ['cp_' + sh], 'n': 1,
                      'plan': {'steps': [{'kernel': 0, 'grid': [148, 1, 1], 'block': [128, 1, 1], 'smem': 98304, 'params': params, 'clear_outputs': False}]},
                      'outputs': outs, 'eval_timeout_s': 10.0})
        keys.append((sh, lbo, sbo))
raw = run_batch(items, label='cp'); json.dump(raw, open('raw_cp.json', 'w'))
out = []
for (sh, lbo, sbo), res in zip(keys, raw.get('results', [])):
    if not res.get('ok'): out.append(dict(shape=sh, lbo=lbo, sbo=sbo, error=str(res.get('error'))[:150])); print(out[-1]); continue
    w = u32s(fetch(res['outputs'][1])); D = np.array(u32s(fetch(res['outputs'][2])), dtype=np.uint32).reshape(128, 256)
    # timing
    cyc, singles, sdone = [], [], []
    for b in range(148):
        R = w[64 * b: 64 * b + 64]
        xs = [8, 16, 32, 64]; ys = [statistics.median([R[2 * (p * 4 + r) + 1] for r in range(3)]) for p in range(4)]
        cyc.append(lsq(xs, ys)[0]); singles.append(R[57])
    # semantics: where did source words land?
    m = (D & 0xF0000000) == 0xA0000000
    lanes = np.where(m.any(axis=1))[0]; cols = np.where(m.any(axis=0))[0]
    src = {}
    for L, c in zip(*np.where(m)):
        idx = int(D[L, c] & 0x0fffffff); boff = idx * 4 - 1024
        src.setdefault(boff, []).append((int(L), int(c)))
    nsrc = len(src); maxrep = max(len(v) for v in src.values()) if src else 0
    # describe the mapping for a few source byte offsets
    samp = {o: src.get(o) for o in (0, 4, 12, 16, 28, 32, 124, 128, 252, 256, 1024, 2048) if o in src}
    other = sorted(set(int(x) for x in D[~m].ravel()) - {SENT})[:4]
    o = dict(shape=sh, lbo=lbo, sbo=sbo, cy_per_copy=statistics.median(cyc), cy_rng=(min(cyc), max(cyc)), single_done=statistics.median(singles),
             lanes=(int(lanes.min()), int(lanes.max()), len(lanes)) if len(lanes) else None,
             cols=(int(cols.min()), int(cols.max()), len(cols)) if len(cols) else None, src_words=nsrc, replication=maxrep,
             sample={str(k): v[:4] for k, v in samp.items()}, src_byte_span=(min(src), max(src)) if src else None, other_vals=[hex(x) for x in other])
    out.append(o); print(json.dumps(o))
json.dump(out, open('res_cp.json', 'w'), indent=1)
np.save('cp_dumps_last.npy', D)
