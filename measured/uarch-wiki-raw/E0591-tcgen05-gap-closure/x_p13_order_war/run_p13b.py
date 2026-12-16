"""run_p13b.py: batch 2. (1) UR WAR with w_edit.cubin (binpatch_w.py: consumer stall 1 + tool-inserted writer wait on the consumer's
read barrier cleared, leaves d=1..32) for all 10 consumers; (2) Law M: lawm (patched artifact 2, unedited) + lawm_e (lawm_edit.cubin);
(3) STTM-queue -> TS-A follow-up sAq_hts (tc5x_p13_order_war_3). Saves raw_p13b.json."""
import sys, json, base64, hashlib
sys.path.insert(0, '.')
import run_p13 as RP
import gen_p13 as G
from run_p13 import KT, row, add_kernel, A2, TD, idesc_dense, R_A1_h, NW, img
A3 = 'tc5x_p13_order_war_3'
cells = []
for mode, lf in enumerate(G.LEAVES_Q):
    for N in (8, 256):
        for r in range(2):
            cells.append((mode, dict(idesc=idesc_dense(128, N), at=256, cdst=256, sv=0x3F803F80, a_off=R_A1_h), dict(var='A', form='hts', N=N, rep=r)))
add_kernel('sAq_hts', A3, G.LEAVES_Q, cells, (TD, 0x40004000, 0, 512))
for k in list(KT):
    if k.startswith('w_'): KT[k]['art'] = 'WEDIT'
ITEMS = [['w_mma_d', 'w_mma_idesc', 'w_mma_adesc', 'w_mma_bdesc', 'w_bar'], ['w_cp_d', 'w_cp_desc', 'w_ldtm', 'w_sttm', 'w_sttm_data'],
         ['lawm', 'lawm_e', 'sAq_hts']]
def build_items():
    from kbrun import get_patched_cubin, seed_u32
    cubs = {}
    for art, fn in ((A2, 'lawm'), (A3, 'sAq_hts')):
        P = json.load(open(art + '.patches.json'))['all']
        cubs[art] = get_patched_cubin(art, fn, P['patch_id'], P['sha'])
    for art, f in (('EDIT', 'lawm_edit.cubin'), ('WEDIT', 'w_edit.cubin')):
        b = open(f, 'rb').read(); cubs[art] = (base64.b64encode(b).decode(), hashlib.sha256(b).hexdigest())
    simg = {'spec': 'uint32;n=%d' % NW, 'seed': {'data_b64': base64.b64encode(__import__('zlib').compress(img.tobytes())).decode(), 'encoding': 'zlib+b64'},
            'role': 'input', 'return': {'mode': 'none'}}
    items, metas = [], []
    for ks in ITEMS:
        outs = [simg]; cubins, funcs, steps, sm = [], [], [], []
        for k in ks:
            v = KT[k]; flat = [x for r in v['rows'] for x in r]; n = len(v['rows']); o0 = len(outs)
            outs += [{'spec': 'uint32;n=%d' % len(flat), 'seed': seed_u32(flat), 'role': 'input', 'return': {'mode': 'none'}},
                     {'spec': 'uint32;n=%d' % (64 * n), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}},
                     {'spec': 'uint32;n=%d' % (128 * v['sc'][3] * n), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}}]
            params = [{'ptr': 'output', 'idx': o0}, {'scalar': 'uint32', 'value': n}, {'ptr': 'output', 'idx': o0 + 1},
                      {'ptr': 'output', 'idx': o0 + 2}, {'ptr': 'output', 'idx': 0}] + [{'scalar': 'uint32', 'value': s & 0xffffffff} for s in v['sc']]
            cubins.append(cubs[v['art']][0]); funcs.append('lawm' if k == 'lawm_e' else k)
            steps.append({'kernel': len(funcs) - 1, 'grid': [1, 1, 1], 'block': [128, 1, 1], 'smem': 98304, 'params': params, 'clear_outputs': False})
            sm.append(dict(func=k, out_idx=[o0, o0 + 1, o0 + 2], sha=cubs[v['art']][1], art=v['art']))
        assert len(outs) <= 16, (ks, len(outs))
        items.append({'cubins': cubins, 'func_names': funcs, 'n': 1, 'plan': {'steps': steps}, 'outputs': outs, 'eval_timeout_s': 10.0})
        metas.append(sm)
    print('items', len(items), 'buffers', [len(i['outputs']) for i in items], 'cubin MB %.1f' % (sum(len(c) for it in items for c in it['cubins']) / 1e6))
    return items, metas
if __name__ == '__main__':
    src3 = open('p13_3.cu').read(); assert src3.count('__sass__(') == len(G.LEAVES_Q)
    from kbrun import run_batch, gpu_spent
    items, metas = build_items()
    if '--dry' in sys.argv: sys.exit(0)
    raw = run_batch(items, label='p13b')
    json.dump(dict(items=ITEMS, metas=metas, kt={k: dict(art=v['art'], meta=v['meta'], sc=v['sc'], rows=v['rows']) for k, v in KT.items() if any(k in it for it in ITEMS)},
                   raw=raw), open('raw_p13b.json', 'w'))
    print('saved raw_p13b.json; results', len(raw.get('results', [])), 'gpu_spent', gpu_spent())
