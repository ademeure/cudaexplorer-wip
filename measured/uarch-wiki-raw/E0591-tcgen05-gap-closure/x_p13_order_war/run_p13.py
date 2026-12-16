"""run_p13.py (x_p13_order_war, E0590): cfgs, CPU validation, one batch, raw save, classification.
usage: python3 run_p13.py check | run | analyse
Artifacts: tc5x_p13_order_war_1 (sA_hts sD_hts sD_hss cD_hts cD_hws_ts cD_qs_ts cD_o2_ts), tc5x_p13_order_war_2 (w_* lawm).
Saves raw_p13.json (run_batch return incl. inlined volume outputs), res_p13.json (per cell classification)."""
import sys, os, json, base64, zlib, struct
SP = '<scratch>'
sys.path.insert(0, SP + '/mcp'); sys.path.insert(0, '.')
import numpy as np
from cfglib import sdesc, idesc_dense, idesc_bs
import gen_p13 as G

def f2u(x): return struct.unpack('<I', struct.pack('<f', x))[0]
def u2f(u): return struct.unpack('<f', struct.pack('<I', int(u) & 0xffffffff))[0]
NW = 24 * 1024
R_B_h, R_A1_h, R_A2_h, R_C, R_C2, R_B_q, R_B_o = 0, 8192, 16384, 24576, 32768, 40960, 49152
img = np.zeros(NW, '<u4')
def fill(lo, n, v): img[lo // 4:(lo + n) // 4] = v
fill(R_B_h, 8192, 0x3F803F80); fill(R_A1_h, 8192, 0x3F803F80); fill(R_A2_h, 8192, 0x40004000)
fill(R_C, 8192, f2u(5.0)); fill(R_C2, 8192, f2u(7.0)); fill(R_B_q, 8192, 0x38383838); fill(R_B_o, 8192, 0x22222222)
TD = f2u(100.0)
lo, hi = sdesc(128, 256)
SV_W = 0x5EED0001; NV2_W = 0x5EED0002; SV_M = 0x5EED0003

def row(**k):
    r = [0] * 24
    r[0] = k.get('idesc', idesc_dense(128, 8)); r[1] = k.get('a_off', R_A1_h); r[2] = lo; r[3] = hi
    r[4] = k.get('b_off', R_B_h); r[5] = lo; r[6] = hi; r[7] = k.get('d', 0); r[8] = k.get('at', 256); r[9] = k.get('sfa', 256)
    r[10] = k.get('sfb', 320); r[11] = k['tag'] & 0xffff; r[12] = k.get('c1', R_C); r[13] = k['mode']; r[14] = k.get('cdst', 0)
    r[15] = hi; r[16] = k.get('nv', 0); r[17] = k.get('nk', 0); r[18] = k.get('sv', 0); r[19] = k.get('nv2', 0); r[20] = 0
    r[21] = k.get('poll', 0)
    return [x & 0xffffffff for x in r]

# ---- kernel table: name -> (artifact, leaves, rows, meta, scalars (tfill_d, tfill_a, tfill_a2, dcols)) ----
KT = {}
REPS = 2
def add_kernel(name, art, leaves, cells, sc):
    rows, meta = [], []
    for (mode, extra, m) in cells:
        t = len(rows)
        rows.append(row(mode=mode, tag=t, **extra)); meta.append(dict(m, mode=mode, leaf=list(leaves[mode]), tag=t))
    KT[name] = dict(art=art, rows=rows, meta=meta, sc=sc)

A1 = 'tc5x_p13_order_war_1'; A2 = 'tc5x_p13_order_war_2'
# item 1a: STTM -> MMA
for kn, var, form in (('sA_hts', 'A', 'hts'), ('sD_hts', 'D', 'hts'), ('sD_hss', 'D', 'hss')):
    cells = []
    for mode, lf in enumerate(G.LEAVES_S):
        for N in (8, 256):
            for r in range(REPS):
                ex = dict(idesc=idesc_dense(128, N), at=256, cdst=256 if var == 'A' else 0,
                          sv=0x3F803F80 if var == 'A' else f2u(5.0), a_off=R_A1_h)
                cells.append((mode, ex, dict(var=var, form=form, N=N, rep=r)))
    add_kernel(kn, A1, G.LEAVES_S, cells, (TD, 0x40004000, 0, 512))
# item 1b: UTCCP -> D (TS forms)
FORMS_C = {'hts': ((8, 64, 256), lambda N: idesc_dense(128, N), 256, R_B_h, 0x40004000, 0, 32.0),
           'hws_ts': ((64, 128), lambda N: idesc_dense(128, N), 256, R_B_h, 0x40004000, 0, 32.0),
           'qs_ts': ((16, 64, 256), lambda N: idesc_bs(128, N, 0, 0, 1), 384, R_B_q, 0x7F7F7F7F, 0x38383838, 32.0),
           'o2_ts': ((16, 64, 256), lambda N: idesc_bs(128, N, 1, 1, 1), 384, R_B_o, 0x7F7F7F7F, 0x22222222, 64.0)}
MTERM = {'sA_hts': 16.0, 'sD_hts': 32.0, 'sD_hss': 16.0}
for f, (Ns, idf, at, boff, ta, ta2, m) in FORMS_C.items():
    cells = []
    for mode, lf in enumerate(G.LEAVES_C):
        for N in Ns:
            for r in range(REPS):
                cells.append((mode, dict(idesc=idf(N), at=at, b_off=boff, c1=R_C, cdst=0), dict(var='D', form=f, N=N, rep=r)))
    add_kernel('cD_' + f, A1, G.LEAVES_C, cells, (TD, ta, ta2, 512))
    MTERM['cD_' + f] = m
# item 2: UR WAR
WSPEC = {
 'mma_d':     dict(nk=1, nv=128),
 'mma_idesc': dict(nk=0, nv=idesc_dense(128, 16)),
 'mma_adesc': dict(nk=2, nv=R_A2_h),
 'mma_bdesc': dict(nk=2, nv=R_A2_h),
 'cp_d':      dict(nk=1, nv=128, c1=R_C),
 'cp_desc':   dict(nk=2, nv=R_C2, c1=R_C),
 'bar':       dict(nk=3, poll=1),
 'bar_mma':   dict(nk=3, poll=1, idesc=idesc_dense(128, 256)),
 'ldtm':      dict(nk=1, nv=384, d=256),
 'sttm':      dict(nk=1, nv=128, sv=SV_W),
 'sttm_data': dict(sv=SV_W, nv2=NV2_W),
}
for c, ex in WSPEC.items():
    if c == 'bar_mma': continue
    cells = []
    for mode, lf in enumerate(G.LEAVES_W):
        for r in range(REPS):
            cells.append((mode, dict(ex), dict(cons=c, mech=lf[0], dist=lf[1], rep=r)))
    add_kernel('w_' + c, A2, G.LEAVES_W, cells, (TD, 0x11111111, 0x22222222, 256))
cells = []
for mode, lf in enumerate(G.LEAVES_M):
    for r in range(REPS):
        cells.append((mode, dict(sv=SV_M), dict(cons='lawm', mech=lf[0], dist=lf[1], rep=r)))
add_kernel('lawm', A2, G.LEAVES_M, cells, (TD, 0x11111111, 0x22222222, 256))
add_kernel('lawm_e', 'EDIT', G.LEAVES_M, cells, (TD, 0x11111111, 0x22222222, 256))   # binpatch_m.py edited cubin, function lawm

ITEMS = [['sA_hts', 'sD_hts', 'sD_hss'], ['cD_hts', 'cD_hws_ts'], ['cD_qs_ts', 'cD_o2_ts'],
         ['w_mma_d', 'w_mma_idesc', 'w_mma_adesc', 'w_mma_bdesc', 'w_bar'], ['w_cp_d', 'w_cp_desc', 'w_ldtm', 'w_sttm', 'w_sttm_data', 'lawm', 'lawm_e']]

def check():
    allk = [k for it in ITEMS for k in it]
    assert sorted(allk) == sorted(KT), (sorted(allk), sorted(KT))
    src = {A1: open('p13_1.cu').read(), A2: open('p13_2.cu').read()}; src['EDIT'] = src[A2].replace('\nlawm(', '\nlawm_e(')
    for k, v in KT.items():
        assert ('\n%s(' % k) in src[v['art']], k
        nleaf = len(v['meta'][0]['leaf']) and max(m['mode'] for m in v['meta']) + 1
        modes = set(m['mode'] for m in v['meta'])
        assert modes == set(range(nleaf)), k
        for r, m in zip(v['rows'], v['meta']):
            assert len(r) == 24 and all(0 <= x < 2 ** 32 for x in r)
            assert r[11] == m['tag']
        # dump words
        n = len(v['rows']); sc = v['sc']
        print('%-12s %-22s cells %3d  dump %6.1f MB  sc %s' % (k, v['art'], n, n * 128 * sc[3] * 4 / 1e6, [hex(x) for x in sc]))
    # leaf counts in the generated source == python leaves (tree size)
    for k, v in KT.items():
        s = src[v['art']]; i = s.index('\n%s(' % k); j = s.find('extern "C"', i + 10); j = len(s) if j < 0 else j
        nb = s[i:j].count('__sass__(')
        assert nb == max(m['mode'] for m in v['meta']) + 1, (k, nb)
    # expected-value sanity: bf16 1.0*1.0*K16 = 16; A old 2.0 -> 32
    assert u2f(TD) == 100.0 and u2f(f2u(5.0)) == 5.0
    print('CHECK OK: %d kernels, %d cells, items %s' % (len(KT), sum(len(v['rows']) for v in KT.values()), [len(i) for i in ITEMS]))

def build_items():
    from kbrun import get_patched_cubin, seed_u32
    cubs = {}
    for art in (A1, A2):
        P = json.load(open(art + '.patches.json'))['all']
        fn = [k for k, v in KT.items() if v['art'] == art][0]
        cubs[art] = get_patched_cubin(art, fn, P['patch_id'], P['sha'])
    import hashlib
    eb = open('lawm_edit.cubin', 'rb').read(); cubs['EDIT'] = (base64.b64encode(eb).decode(), hashlib.sha256(eb).hexdigest())
    items, metas = [], []
    simg = {'spec': 'uint32;n=%d' % NW, 'seed': {'data_b64': base64.b64encode(zlib.compress(img.tobytes())).decode(), 'encoding': 'zlib+b64'},
            'role': 'input', 'return': {'mode': 'none'}}
    for ks in ITEMS:
        outs = [simg]; cubins, funcs, steps, sm = [], [], [], []
        for k in ks:
            v = KT[k]; flat = [x for r in v['rows'] for x in r]; n = len(v['rows'])
            o0 = len(outs)
            outs += [{'spec': 'uint32;n=%d' % len(flat), 'seed': seed_u32(flat), 'role': 'input', 'return': {'mode': 'none'}},
                     {'spec': 'uint32;n=%d' % (64 * n), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}},
                     {'spec': 'uint32;n=%d' % (128 * v['sc'][3] * n), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}}]
            params = [{'ptr': 'output', 'idx': o0}, {'scalar': 'uint32', 'value': n}, {'ptr': 'output', 'idx': o0 + 1},
                      {'ptr': 'output', 'idx': o0 + 2}, {'ptr': 'output', 'idx': 0}] + \
                     [{'scalar': 'uint32', 'value': s & 0xffffffff} for s in v['sc']]
            cubins.append(cubs[v['art']][0]); funcs.append('lawm' if k == 'lawm_e' else k)
            steps.append({'kernel': len(funcs) - 1, 'grid': [1, 1, 1], 'block': [128, 1, 1], 'smem': 98304, 'params': params,
                          'clear_outputs': False})
            sm.append(dict(func=k, out_idx=[o0, o0 + 1, o0 + 2], sha=cubs[v['art']][1]))
        items.append({'cubins': cubins, 'func_names': funcs, 'n': 1, 'plan': {'steps': steps}, 'outputs': outs, 'eval_timeout_s': 10.0})
        metas.append(sm)
    tot = sum(len(c) for it in items for c in it['cubins'])
    print('items', len(items), 'embedded cubin b64 MB %.1f' % (tot / 1e6))
    return items, metas

if __name__ == '__main__':
    if sys.argv[1] == 'check':
        check()
    elif sys.argv[1] == 'run':
        check()
        from kbrun import run_batch, gpu_spent
        items, metas = build_items()
        if '--dry' in sys.argv: sys.exit(0)
        raw = run_batch(items, label='p13')
        json.dump(dict(items=ITEMS, metas=metas, kt={k: dict(art=v['art'], meta=v['meta'], sc=v['sc'], rows=v['rows']) for k, v in KT.items()},
                       raw=raw), open('raw_p13.json', 'w'))
        print('saved raw_p13.json; results', len(raw.get('results', [])), 'keys', list(raw.keys())[:10])
        print('gpu_spent', gpu_spent())
