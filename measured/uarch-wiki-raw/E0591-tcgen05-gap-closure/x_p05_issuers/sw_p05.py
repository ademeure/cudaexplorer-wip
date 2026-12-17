"""sw_p05.py [plan|submit|submit_two]: (submit_two = only the two-CTA steps I7, split into items of <= 5 steps;
the first submit put 6 steps = 18 buffers in one item and the worker refused it: 'worker layout has 18 buffers > 16')
 package p05_issuers, ONE batch on artifact tc5x_p05_issuers_1 (gen_p05.py).
plan  : build every cfg, validate on CPU (column budgets, overlaps, exact fp32 expectations, uniqueness), write plan_p05.json (no GPU)
submit: same, then run_batch once, save raw/raw_p05_0.json and items_meta_p05.json (analysis: ana_p05.py)"""
import sys, json, os, struct
HERE = os.path.dirname(os.path.abspath(__file__))
SP = '<scratch>'
sys.path.insert(0, SP + '/mcp'); sys.path.insert(0, HERE)
from cfglib import idesc_dense, idesc_bs
mode = sys.argv[1] if len(sys.argv) > 1 else 'plan'
ART = 'tc5x_p05_issuers_1'
LO, HI = 8 << 16, (256 >> 4) | (1 << 14)
LAD = (2, 4, 8, 16); NREPS = 3
def ladw(l): return sum((x & 0xff) << (8 * i) for i, x in enumerate(l))
def f2u(x):
    u = struct.unpack('<I', struct.pack('<f', x))[0]
    assert struct.unpack('<f', struct.pack('<I', u))[0] == x, x
    return u
NMMA = 1 + NREPS * sum(16 * l for l in LAD)          # 1441 MMAs into every issuer's D
AVAL = [1.0, 2.0, 3.0, 4.0]                           # per-warp A value (distinct per issuer)
# per element format: (A-region u32 fill for value v, B fill (1.0), K per MMA, SF fill)
def bfp(v): h = struct.unpack('<I', struct.pack('<f', v))[0] >> 16; return h | (h << 16)
E4M3 = {1.0: 0x38, 2.0: 0x40, 3.0: 0x44, 4.0: 0x48, 5.0: 0x4a, 6.0: 0x4c}
E2M1 = {1.0: 0x2, 2.0: 0x4, 3.0: 0x5, 4.0: 0x6, 5.0: 0x6, 6.0: 0x7}
FMT = {
 'bf16': (lambda v: bfp(v), bfp(1.0), 16, 0),
 'mxf8': (lambda v: E4M3[v] * 0x01010101, 0x38383838, 32, 0x7f7f7f7f),
 'mxf4': (lambda v: (E2M1[v] | E2M1[v] << 4) * 0x01010101, 0x22222222, 64, 0x7f7f7f7f),
 'nvf4': (lambda v: (E2M1[v] | E2M1[v] << 4) * 0x01010101, 0x22222222, 64, 0x38383838),
}
FORM_KIND = {'h_ss': 'bf16', 'h_ts': 'bf16', 'hws_ss': 'bf16', 'hws_ts': 'bf16', 'qs_ss': 'mxf8', 'o2_ss': 'mxf4', 'o4_ss': 'nvf4'}
def idesc_of(form, M, N):
    k = FORM_KIND[form]
    if k == 'bf16': return idesc_dense(M, N)
    if k == 'mxf8': return idesc_bs(M, N, 0, 0, 1)
    if k == 'mxf4': return idesc_bs(M, N, 1, 1, 1)
    return idesc_bs(M, N, 1, 1, 0)

def mm3_cfg(form, M, N, ni, astride=None, dstride=None, ncol=None, perm=False, mod='plain', tag=''):
    ts = form.endswith('_ts'); ws = 'ws' in form; bs = form in ('qs_ss', 'o2_ss', 'o4_ss')
    kind = FORM_KIND[form]; K = FMT[kind][2]
    foot = (N * M // 128) if (ws and M < 128) else N                      # D columns per issuer (.ws M32/M64: N*M/128, E0589 2.6)
    dstride = foot if dstride is None else dstride
    ncol = foot if ncol is None else ncol
    nl = 16 if (M == 64 and not ws) else 32
    if astride is None: astride = 32 if ts else 8192
    aval = [AVAL[(w * astride) // (32 if ts else 8192)] for w in range(4)]
    exp = [f2u(NMMA * K * aval[w]) for w in range(4)]
    if perm: exp = [exp[1], exp[0], exp[3], exp[2]]                        # NEGATIVE CONTROL: expectations swapped between issuers
    lim = 384 if ts else (256 if bs else 512)
    S = min(lim, -(-max(ni * dstride, ncol + (ni - 1) * dstride) // 32) * 32)
    row = [idesc_of(form, M, N), 0, LO, HI, 48 * 1024, LO, HI, 0, 384, 256, 320, dstride, ni, ladw(LAD), NREPS, 1,
           astride if not ts else 0, astride if ts else 0, ncol, 0] + exp + [nl, S] + [0] * 6
    if not ts: row[16] = astride
    assert len(row) == 32
    # ---- CPU validation
    regs = [(w * dstride, w * dstride + foot) for w in range(ni)]
    for i in range(ni):
        for j in range(i + 1, ni): assert regs[i][1] <= regs[j][0], ('D overlap', form, M, N, ni)
    assert regs[-1][1] <= lim, ('D beyond budget', form, M, N, ni, regs[-1], lim)
    assert S <= lim and S % 32 == 0
    if ts: assert 384 + 32 * 3 + 8 <= 512
    for e in exp: assert e != 0x7fc0dead
    if not perm and astride: assert len(set(exp[:ni])) == ni, 'expectations not unique per issuer'
    assert NMMA * K * max(aval) < 2 ** 24
    meta = dict(form=form, mod=mod, M=M, N=N, nissue=ni, astride=astride, dstride=dstride, ncol=ncol, nl=nl, S=S, kind=kind,
                aval=aval[:ni], expect=[NMMA * K * aval[w] for w in range(ni)], perm=perm, tag=tag, nmma=NMMA)
    return meta, row

STEPS = []   # (item_id, func, grid, [(meta,row)], fills(scalars))
def fills_for(form):
    kind = FORM_KIND[form]; fa, fb, K, fsf = FMT[kind]
    regs = [fa(v) for v in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)] + [fb] * 6
    ft = [bfp(v) for v in AVAL]                                            # TS A regions (bf16 only here)
    return regs + [fsf] + ft
# ---- item 1: h_ss + h_ts replicas of mm2_multi with every issuer's D (+ negative controls, same-A control)
c = []
for M, N in [(128, 16), (128, 32), (128, 64), (64, 16), (64, 32), (64, 64), (128, 128), (64, 128), (128, 256), (64, 256)]:
    for ni in (1, 2, 4):
        if ni * N <= 256: c.append(mm3_cfg('h_ss', M, N, ni, tag='replica'))
c.append(mm3_cfg('h_ss', 128, 64, 2, perm=True, tag='NEG_perm'))
c.append(mm3_cfg('h_ss', 128, 64, 2, dstride=128, ncol=65, tag='NEG_gapcol'))     # col 64 of each issuer is outside its D -> sentinel
c.append(mm3_cfg('h_ss', 128, 64, 4, astride=0, tag='sameA'))
c.append(mm3_cfg('h_ss', 128, 16, 4, tag='replica_dup'))
STEPS.append(('I1', 'mm3_h_ss_plain', 148, c))
c = []
for M, N in [(128, 8), (128, 16), (128, 32), (128, 64), (64, 8), (64, 16), (64, 64), (128, 128)]:
    for ni in (1, 2, 4):
        if ni * N <= 256: c.append(mm3_cfg('h_ts', M, N, ni, tag='replica'))
c.append(mm3_cfg('h_ts', 128, 128, 3, tag='ni3_N128'))
c.append(mm3_cfg('h_ts', 128, 16, 4, perm=True, tag='NEG_perm'))
c.append(mm3_cfg('h_ts', 128, 16, 4, astride=0, tag='sameA'))
STEPS.append(('I1', 'mm3_h_ts_plain', 148, c))
# ---- item 2: TS A_KEEP with 1/2/4 issuers, distinct A per warp (res_b4 cells), + same-A control + negative control
c = []
for M, N in [(128, 16), (128, 64), (64, 16)]:
    for ni in (1, 2, 4): c.append(mm3_cfg('h_ts', M, N, ni, mod='akeep', tag='b4'))
c.append(mm3_cfg('h_ts', 128, 16, 4, astride=0, mod='akeep', tag='sameA'))
c.append(mm3_cfg('h_ts', 128, 16, 4, perm=True, mod='akeep', tag='NEG_perm'))
STEPS.append(('I2', 'mm3_h_ts_akeep', 148, c))
# ---- item 3 (risky: 512-column D): h_ss ni4 N128, ni2 N256; hws_ss 512-col cells
c = []
for M, N, ni in [(128, 128, 4), (64, 128, 4), (128, 256, 2), (64, 256, 2), (128, 128, 3), (128, 256, 1)]:
    c.append(mm3_cfg('h_ss', M, N, ni, tag='512col'))
STEPS.append(('I3', 'mm3_h_ss_plain', 148, c))
c = []
for M, N, ni in [(128, 128, 4), (128, 256, 2), (64, 256, 4), (128, 128, 1), (128, 256, 1)]:
    c.append(mm3_cfg('hws_ss', M, N, ni, tag='512col'))
STEPS.append(('I3', 'mm3_hws_ss_plain', 148, c))
# ---- item 4: .ws SS issuers
c = []
for M, N in [(128, 64), (32, 64), (32, 256), (64, 128), (64, 64)]:
    for ni in (1, 2, 4): c.append(mm3_cfg('hws_ss', M, N, ni, tag='ws'))
c.append(mm3_cfg('hws_ss', 128, 128, 2, tag='ws'))
c.append(mm3_cfg('hws_ss', 32, 64, 4, perm=True, tag='NEG_perm'))
STEPS.append(('I4', 'mm3_hws_ss_plain', 148, c))
# ---- item 5: .ws TS issuers
c = []
for M, N in [(128, 64), (32, 256), (64, 128), (32, 64)]:
    for ni in (1, 2, 4): c.append(mm3_cfg('hws_ts', M, N, ni, tag='ws'))
for ni in (1, 2, 3): c.append(mm3_cfg('hws_ts', 128, 128, ni, tag='ws'))
c.append(mm3_cfg('hws_ts', 128, 64, 4, perm=True, tag='NEG_perm'))
STEPS.append(('I5', 'mm3_hws_ts_plain', 148, c))
# ---- item 6: block-scaled issuers (qs / o2 / o4), D budget 256 columns (SF at 256..383)
for form in ('qs_ss', 'o2_ss', 'o4_ss'):
    c = []
    for N, nis in [(64, (1, 2, 4)), (128, (1, 2)), (256, (1,)), (16, (1, 2, 4))]:
        for ni in nis: c.append(mm3_cfg(form, 128, N, ni, tag='bs'))
    c.append(mm3_cfg(form, 128, 64, 4, perm=True, tag='NEG_perm'))
    STEPS.append(('I6', f'mm3_{form}_plain', 148, c))
# ---- item 7: two CTAs / SM with absolute stamps (two3_*), want 1 (grid 148) and 2 (grid 296)
PW = 1 | (0 << 8) | (16 << 16) | (4 << 24)      # single reps: partner issues 1 / idle / 16 / 4 MMAs (rank 0 always 1)
def two_cfg(form, M, N, want):
    at = 224
    row = [idesc_dense(M, N), 0, LO, HI, 48 * 1024, LO, HI, 0, at, 0, 0, PW, want, ladw(LAD), NREPS | (1 << 8), N - 1]
    assert N <= at or form != 'h_ts'
    assert N <= 256
    return dict(form=form, M=M, N=N, want=want, pw=PW), row
for fn, form, MNs in (('two3_h_ss', 'h_ss', [(128, 16), (128, 64), (128, 128), (128, 256), (64, 64), (64, 256)]),
                      ('two3_h_ts', 'h_ts', [(128, 16), (128, 64), (128, 128)]),
                      ('two3_h_ss_ak', 'h_ss_ak', [(128, 16), (128, 32), (128, 64), (64, 16), (64, 64)])):
    for want, grid in ((1, 148), (2, 296)):
        STEPS.append(('I7', fn, grid, [two_cfg(form, M, N, want) for M, N in MNs]))

def build_items(cub, only=None):
    from collections import OrderedDict
    by = OrderedDict()
    for iid, fn, grid, cl in STEPS:
        if only and not iid.startswith(only): continue
        if only == 'I7' and fn == 'two3_h_ts' and grid == 148: continue   # budget: 1-CTA TS baseline exists in x_misc2/raw/raw_two_0.json
        k = 0
        while len(by.get(f'{iid}{"_%d" % k if k else ""}', [])) >= 5: k += 1     # <= 5 steps = 15 buffers per item (limit 16)
        by.setdefault(f'{iid}{"_%d" % k if k else ""}', []).append((fn, grid, cl))
    items, metas = [], []
    for iid, steps in by.items():
        cubins, funcs, outs, psteps, smeta = [], [], [], [], []
        for k, (fn, grid, cl) in enumerate(steps):
            two = fn.startswith('two3')
            W = 16 if two else 32
            flat = [x & 0xffffffff for _, r in cl for x in r]
            assert len(flat) == W * len(cl)
            nres = (128 if two else 512) * len(cl) * grid
            ndump = 256 * len(cl) if two else 1024 * len(cl)
            o0 = len(outs)
            from kbrun import seed_u32
            outs += [{'spec': 'uint32;n=%d' % len(flat), 'seed': seed_u32(flat), 'role': 'input', 'return': {'mode': 'none'}},
                     {'spec': 'uint32;n=%d' % nres, 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}},
                     {'spec': 'uint32;n=%d' % ndump, 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}}]
            if two:
                sc = [0x3f803f80, 0x3f803f80, 0]
            else:
                sc = fills_for(cl[0][0]['form'])
            params = [{'ptr': 'output', 'idx': o0}, {'scalar': 'uint32', 'value': len(cl)}, {'ptr': 'output', 'idx': o0 + 1},
                      {'ptr': 'output', 'idx': o0 + 2}] + [{'scalar': 'uint32', 'value': s & 0xffffffff} for s in sc]
            cubins.append(cub); funcs.append(fn)
            psteps.append({'kernel': k, 'grid': [grid, 1, 1], 'block': [128, 1, 1], 'smem': 98304, 'params': params,
                           'clear_outputs': False})
            smeta.append(dict(func=fn, grid=grid, out_idx=[o0, o0 + 1, o0 + 2], cells=[m for m, _ in cl], rows=[r for _, r in cl],
                              scalars=sc))
        to = 5.0 if iid == 'I3' else 10.0
        items.append({'cubins': cubins, 'func_names': funcs, 'n': 1, 'plan': {'steps': psteps}, 'outputs': outs, 'eval_timeout_s': to})
        metas.append(dict(item=iid, steps=smeta, eval_timeout_s=to))
    return items, metas

if __name__ == '__main__':
    os.chdir(HERE)
    ncell = sum(len(cl) for _, _, _, cl in STEPS)
    print('steps', len(STEPS), 'cells', ncell, 'items', len(set(s[0] for s in STEPS)), file=sys.stderr)
    if mode == 'plan':
        items, metas = build_items('CUBIN')
        json.dump(metas, open('plan_p05.json', 'w'), indent=1)
        for m in metas:
            print(m['item'], [(s['func'], s['grid'], len(s['cells'])) for s in m['steps']])
        sys.exit(0)
    from kbrun import get_patched_cubin, run_batch, gpu_spent
    P = json.load(open(ART + '.patches.json'))['all']
    cub, sha = get_patched_cubin(ART, 'mm3_h_ss_plain', P['patch_id'], P['sha'])
    items, metas = build_items(cub, only=('I7' if mode == 'submit_two' else None))
    tot = sum(len(json.dumps(it)) for it in items)
    print('payload MB', tot / 1e6, file=sys.stderr)
    assert tot < 38e6
    json.dump(dict(metas=metas, sha=sha, patch=P), open('items_meta_p05.json', 'w'), indent=1)
    tagr = 'two' if mode == 'submit_two' else '0'
    if os.path.exists(f'raw/raw_p05_{tagr}.json'): sys.exit('raw/raw_p05_%s.json exists; refusing to overwrite' % tagr)
    json.dump(dict(metas=metas, sha=sha, patch=P), open(f'items_meta_p05_{tagr}.json', 'w'), indent=1)
    raw = run_batch(items, label='p05_' + tagr)
    os.makedirs('raw', exist_ok=True)
    json.dump(raw, open(f'raw/raw_p05_{tagr}.json', 'w'))
    print('results' in raw, raw.get('modal_wait_s'), 'spent', gpu_spent(), file=sys.stderr)
