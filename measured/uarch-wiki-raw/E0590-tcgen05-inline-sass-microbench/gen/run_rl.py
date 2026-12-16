import sys, json; sys.path.insert(0, '../../mcp'); sys.path.insert(0, '.')
from kbrun import *; from cfglib import *
from gen_rl import DIST, PRODS
cons = sys.argv[1]; name = sys.argv[2] if len(sys.argv) > 2 else 'tc5_rl'
P = json.load(open(name + '.patches.json'))['all']
cub, sha = get_patched_cubin(name, 'rl_' + cons, P['patch_id'], P['sha'])
SENT = 0x7fc0dead
IDX = idesc_dense(128, 16, 2, 1, 1) if cons == 'imma' else idesc_dense(128, 16)
FILL = 0x01010101 if cons == 'imma' else 0x3f803f80
prm = [FILL, 8 << 16, 16 | (1 << 14), IDX, SENT, 0x5a5a0001, 0] + [0] * 9
prmw = prm * 32
def mk(mode):
    it = simple_item(cub, 'rl_' + cons, [mode], 256, [], timeout=2.0)
    it['outputs'].append({'spec': 'uint32;n=%d' % len(prmw), 'seed': seed_u32(prmw), 'role': 'input', 'return': {'mode': 'none'}})
    it['plan']['steps'][0]['params'].append({'ptr': 'output', 'idx': 1})
    return it
modes = list(range(len(PRODS) * len(DIST)))
res_all = {}
for b0 in range(0, len(modes), 33):
    ms = modes[b0:b0 + 33]
    r = run_batch([mk(m) for m in ms], label='rl-' + cons)
    for m, res in zip(ms, r['results']):
        st, w = out_words(res)
        res_all[m] = (st, w[200:204] if w else None)
json.dump({str(k): v for k, v in res_all.items()}, open(f'rl_{cons}.json', 'w'))
for p_i, p in enumerate(PRODS):
    line = []
    for d_i, d in enumerate(DIST):
        st, w = res_all[p_i * len(DIST) + d_i]
        if st != 'ok' or not w: tag = st[:4]
        else:
            v, c0, c1, tb = w
            if cons == 'ldtm': tag = 'NEW' if v == (0xc0de0000 | 384) else ('OLD' if v == (0xc0de0000 | 256) else hex(v))
            else: tag = ('OLD' if c0 != SENT else '') + ('NEW' if c1 != SENT else '') or 'none'
        line.append(f'{d}:{tag}')
    print(p, ' '.join(line))
