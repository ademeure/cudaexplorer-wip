"""ord5.py: run gen_x5 kernels (tc5x_utccp_7): UTCQMMA TS e4m3 and UTCIMMA TS s8, variants A/D/W, N = 8/64/256, 3 reps.
Image = ord2 image + [90112, 98304) filled with 0x01 bytes (s8 1 for A-new and B of UTCIMMA). Classification inline (an_ord2 logic,
uint32 compare so it works for s32 accumulators). Saves raw_ord5.json, res_ord5.json."""
import sys, json, base64, zlib, struct
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, '.')
import numpy as np
from kbrun import *
import ord2
from cfglib import sdesc, idesc_dense
from gen_x5 import KERNELS, kname
from an_ord2 import lane_ranges
ART = 'tc5x_utccp_7'
img = ord2.img.copy(); img[90112 // 4:] = 0x01010101
lo, hi = ord2.lo, ord2.hi
R_I1 = 90112
def f2u(x): return struct.unpack('<I', struct.pack('<f', x))[0]
CFG = {'qts': dict(idesc=lambda N: idesc_dense(128, N, 1, 0, 0), b=ord2.R_B_q, anew=ord2.R_A_q, tfa=0x40404040, isint=False),
       'its': dict(idesc=lambda N: idesc_dense(128, N, 2, 1, 1), b=R_I1, anew=R_I1, tfa=0x02020202, isint=True)}
META = [(N, r) for N in (8, 64, 256) for r in range(3)]
def row(form, var, N, tag):
    c = CFG[form]
    return [c['idesc'](N), 0, lo, hi, c['b'], lo, hi, 0, 256, 0, 0, tag, c['anew'] if var == 'A' else ord2.R_C, 1, 256, hi]
def classify(form, sh, var, N, D):
    isint = CFG[form]['isint']
    val = (lambda x: np.uint32(int(x) & 0xffffffff)) if isint else (lambda x: np.uint32(f2u(x)))
    def add_(a, b):   # D old/copy word + MMA term, in the accumulator's arithmetic
        if isint: return np.uint32((int(a) + int(b)) & 0xffffffff)
        return np.uint32(f2u(struct.unpack('<f', struct.pack('<I', int(a)))[0] + b))
    TD, C = np.uint32(ord2.TD), np.uint32(f2u(5.0))
    m = 64; w = 8 if sh == '128x256b' else 4
    cov = np.zeros((128, 256), bool); cov[:, :w] = True
    colN = np.arange(256)[None, :] < N
    sub = D[:, :256]; cls = {}
    def add(name, mask):
        n = int(mask.sum())
        if n: cls[name] = dict(n=n, lanes=lane_ranges(np.where(mask.any(axis=1))[0].tolist())[:12])
    if var == 'D':
        ok, st, lost = add_(C, m), add_(TD, m), C
        add('ok', cov & (sub == ok)); add('stale_read', cov & (sub == st)); add('lost', cov & (sub == lost))
        add('other_cov', cov & (sub != ok) & (sub != st) & (sub != lost)); add('uncov_bad', ~cov & colN & (sub != st))
    elif var == 'W':
        mv = val(m)
        add('ok', cov & (sub == C)); add('mma_after_copy', cov & (sub == mv)); add('other_cov', cov & (sub != C) & (sub != mv))
        add('uncov_bad', ~cov & colN & (sub != mv))
    else:
        nnew = 32 if w == 8 else 16
        ok = val(nnew * 1 + (32 - nnew) * 2); old = val(64)
        s = sub[:, :N]
        add('ok', s == ok); add('stale', s == old); add('other', (s != ok) & (s != old))
    return cls
if __name__ == '__main__':
    P = json.load(open(ART + '.patches.json'))['all']
    cub = get_patched_cubin(ART, kname(*KERNELS[0]), P['patch_id'], P['sha'])[0]
    items = []
    for (form, sh, var) in KERNELS:
        rows = [row(form, var, N, k) for k, (N, r) in enumerate(META)]
        flat = [x for rr in rows for x in rr]; n = len(rows)
        outs = [{'spec': 'uint32;n=%d' % len(flat), 'seed': seed_u32(flat), 'role': 'input', 'return': {'mode': 'none'}},
                {'spec': 'uint32;n=%d' % (4 * n), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}},
                {'spec': 'uint32;n=%d' % (128 * 512 * n), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}},
                {'spec': 'uint32;n=%d' % ord2.NW, 'seed': {'data_b64': base64.b64encode(zlib.compress(img.tobytes())).decode(), 'encoding': 'zlib+b64'},
                 'role': 'input', 'return': {'mode': 'none'}}]
        params = [{'ptr': 'output', 'idx': 0}, {'scalar': 'uint32', 'value': n}, {'ptr': 'output', 'idx': 1},
                  {'ptr': 'output', 'idx': 2}, {'ptr': 'output', 'idx': 3}, {'scalar': 'uint32', 'value': ord2.TD},
                  {'scalar': 'uint32', 'value': CFG[form]['tfa']}]
        items.append({'cubins': [cub], 'func_names': [kname(form, sh, var)], 'n': 1,
                      'plan': {'steps': [{'kernel': 0, 'grid': [1, 1, 1], 'block': [128, 1, 1], 'smem': 98304, 'params': params,
                                          'clear_outputs': False}]}, 'outputs': outs, 'eval_timeout_s': 8.0})
    raw = run_batch(items, label='ord5')
    json.dump(dict(kernels=KERNELS, meta=META, raw=raw), open('raw_ord5.json', 'w'))
    out = []
    for (form, sh, var), res in zip(KERNELS, raw.get('results', [])):
        if not res.get('ok') or not res.get('outputs'):
            out.append(dict(form=form, shape=sh, var=var, error=str(res.get('error'))[:300])); print(out[-1]); continue
        T = u32s(fetch(res['outputs'][1])); D = np.array(u32s(fetch(res['outputs'][2])), dtype=np.uint32).reshape(len(META), 128, 512)
        for j, (N, r) in enumerate(META):
            c = classify(form, sh, var, N, D[j])
            o = dict(form=form, shape=sh, var=var, N=N, rep=r, t_issue=T[4 * j], t_done=T[4 * j + 1], classes=c,
                     d00=hex(int(D[j][0, 0])), d_l127c0=hex(int(D[j][127, 0])))
            out.append(o); print(form, sh, var, N, r, o['t_issue'], o['t_done'], {k: (v['n'], v['lanes'][:4]) for k, v in c.items()}, o['d00'])
    json.dump(out, open('res_ord5.json', 'w'), indent=1)
