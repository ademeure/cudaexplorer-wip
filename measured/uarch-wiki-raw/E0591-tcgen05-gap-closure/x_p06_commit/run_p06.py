"""run_p06.py <artifact> [--dry] : build every GPU cell of package p06_commit as ONE batch (multi-step items where safe, one risky
cell per item), validate on CPU, submit, save raw_p06_<tag>.json (volume outputs inlined) and res_p06_<tag>.json (decoded, per-rung)."""
import sys, json, struct, statistics as st, base64, zlib, os
SP = '<scratch>'
sys.path.insert(0, SP + '/mcp'); sys.path.insert(0, '.')
import kbrun
from kbrun import seed_u32, run_batch, fetch, u32s, get_patched_cubin, gpu_spent
from cfglib import cfg, f32bits, idesc_dense
from kinds import cell as kcell, KINDS

art = sys.argv[1]; DRY = '--dry' in sys.argv
tag = [a for a in sys.argv[2:] if not a.startswith('--')]
tag = tag[0] if tag else art
G = 148; NCL = 74
M32 = 0xffffffff

def k16(ks):
    ks = list(ks) + [0] * (4 - len(ks))
    return (ks[0] & 0xffff) | ((ks[1] & 0xffff) << 16), (ks[2] & 0xffff) | ((ks[3] & 0xffff) << 16)

# ------------------------------------------------------------------ CORE 1: cm_<form>
KL = [(1, 2, 3, 4), (8, 16, 32, 64), (128, 256)]
C1 = [('h_ss', 'bf16', [(128, 256), (128, 64), (64, 64)], False, False),
      ('h_ts', 'bf16', [(128, 256), (128, 64), (64, 64)], True, False),
      ('hws_ss', 'bf16', [(128, 64), (64, 64), (32, 64)], False, True),
      ('qs_ss', 'mxf8', [(128, 256), (128, 64)], False, False),
      ('o4_ts', 'nvf4', [(128, 256), (128, 64)], True, False)]
MMA_CY = {('h_ss', 128, 256): 128, ('h_ss', 128, 64): 48, ('h_ss', 64, 64): 32, ('h_ts', 128, 256): 128, ('h_ts', 128, 64): 32,
          ('h_ts', 64, 64): 32, ('hws_ss', 128, 64): 48, ('hws_ss', 64, 64): 32, ('hws_ss', 32, 64): 28, ('qs_ss', 128, 256): 128,
          ('qs_ss', 128, 64): 48, ('o4_ts', 128, 256): 128, ('o4_ts', 128, 64): 32}   # README §3.3 table (cy/MMA)

def cm_rows(form, kind, shapes, ts, ws):
    rows, metas, fills = [], [], None
    for (M, N) in shapes:
        f, fl, meta, base = kcell(kind, M, N, ts=ts, ws=ws)
        assert f == form, (f, form)
        fills = fl
        for ks in KL:
            r = list(base); r[13], r[15] = k16(ks)
            rows.append(r); metas.append(dict(form=form, kind=kind, M=M, N=N, ks=list(ks), expect=KINDS[kind][4],
                                              nmma=1 + 3 * sum(ks), mma_cy=MMA_CY[(form, M, N)]))
    return rows, metas, fills

# ------------------------------------------------------------------ CORE 2: c2_cm (32-word rows)
def c2_row(M, N, ks, mask, mode, lim=8, limb=64):
    base = cfg(idesc_dense(M, N, 1, 1, 1), expect=16.0, check_col=N - 1)
    r = list(base); r[13], r[15] = k16(ks)
    ext = [mask, mode, lim, 3, limb] + [0] * 11
    nm = 1 + 3 * sum(k for k in ks if k != 0xffff)
    return r + ext, dict(M=M, N=N, ks=list(ks), mask=mask, mode=mode, lim=lim, limb=limb, nmma=nm)

C2_MC = [c2_row(256, 64, (1, 2, 4, 8), 3, 2), c2_row(256, 64, (16, 32, 64, 0xffff), 3, 2),
         c2_row(256, 256, (1, 2, 4, 8), 3, 2), c2_row(256, 256, (16, 32, 64, 0xffff), 3, 2)]
C2_M1 = [c2_row(256, 64, (1, 2, 4, 0xffff), 1, 2)]                  # mask 1: own bar only; rank 1 checks its bar (bounded): negative control
C2_NM = [c2_row(256, 64, (1, 2, 4, 0xffff), 3, 1 | 2, lim=4, limb=64)]  # UTCBAR.2CTA (no multicast); rank 1 checks its bar (bounded)
CG2_ERR = [(128, 8), (256, 8), (64, 64), (128, 24), (256, 24)]      # gen/res_cg2.json cg2_h_ss ERROR rows (715), gated single cells

# ------------------------------------------------------------------ CORE 4: cbt2 (32-word rows)
def cbt_row(sec, lim=8, mask=0, limf=4):
    base = cfg(idesc_dense(128, 64, 1, 1, 1), expect=16.0, check_col=63)
    return list(base) + [sec, lim, mask, limf, 0x80000000, 0] + [0] * 10

CBT_SAFE_A = [cbt_row(1 | 2 | 4)]          # A + B (mode-0 replica first) + C
CBT_SAFE_B = [cbt_row(2 | 32)]             # B with the mode-6 replica first (fresh-kernel order check)
CBT_D1 = [cbt_row(8, lim=8, mask=1)]
CBT_D80 = [cbt_row(8, lim=8, mask=0x80000000)]

FILL_BF16 = (KINDS['bf16'][2], KINDS['bf16'][2], 0)

def step_item(cub, steps, timeout, salvage=False):
    """steps: list of (func, cfg_words, ncfg, res_words, dump_words, grid, fills). One output triple (cfg, res, dump) per step."""
    outs, plan, funcs = [], [], []
    for si, (func, cw, ncfg, rw, dw, grid, fills) in enumerate(steps):
        o = len(outs)
        outs += [{'spec': 'uint32;n=%d' % len(cw), 'seed': seed_u32(cw), 'role': 'input', 'return': {'mode': 'none'}},
                 {'spec': 'uint32;n=%d' % rw, 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}},
                 {'spec': 'uint32;n=%d' % dw, 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}}]
        params = [{'ptr': 'output', 'idx': o}, {'scalar': 'uint32', 'value': ncfg}, {'ptr': 'output', 'idx': o + 1},
                  {'ptr': 'output', 'idx': o + 2}] + [{'scalar': 'uint32', 'value': s & M32} for s in fills]
        plan.append({'kernel': si, 'grid': [grid, 1, 1], 'block': [128, 1, 1], 'smem': 98304 + 2048, 'params': params, 'clear_outputs': False})
        funcs.append(func)
    it = {'cubins': [cub] * len(steps), 'func_names': funcs, 'n': 1, 'plan': {'steps': plan}, 'outputs': outs, 'eval_timeout_s': timeout}
    if salvage: it['salvage'] = {'outputs': [3 * i + 1 for i in range(len(steps))], 'snapshots': 1, 'interval_s': 0.2}
    return it

def build(cub):
    items, index = [], []
    # item 0: CORE 1, five forms as five steps
    steps, sm = [], []
    for form, kind, shapes, ts, ws in C1:
        rows, metas, fills = cm_rows(form, kind, shapes, ts, ws)
        steps.append(('cm_' + form, [w for r in rows for w in r], len(rows), 64 * len(rows) * G, 256 * len(rows), G, fills))
        sm.append(dict(func='cm_' + form, rows=rows, metas=metas, fills=fills))
    items.append(step_item(cub, steps, 10.0)); index.append(('core1', sm))
    # item 1: CORE 2 multicast mask 3 then mask 1 (2 steps)
    st2 = [('c2_cm', [w for r, _ in C2_MC for w in r], len(C2_MC), 64 * len(C2_MC) * NCL, 16, G, FILL_BF16),
           ('c2_cm', [w for r, _ in C2_M1 for w in r], len(C2_M1), 64 * len(C2_M1) * NCL, 16, G, FILL_BF16)]
    items.append(step_item(cub, st2, 6.0, salvage=True)); index.append(('core2_mc', [dict(rows=C2_MC), dict(rows=C2_M1)]))
    # item 2: CORE 2 UTCBAR.2CTA without multicast (never executed before: own item)
    items.append(step_item(cub, [('c2_cm', [w for r, _ in C2_NM for w in r], 1, 64 * NCL, 16, G, FILL_BF16)], 4.0, salvage=True))
    index.append(('core2_nomc', [dict(rows=C2_NM)]))
    # items 3..7: CORE 2 cg2 ERROR rows, one gated single cell each (grid 2 = one cluster)
    for (M, N) in CG2_ERR:
        r, m = c2_row(M, N, (1, 0, 0, 0), 3, 2, lim=4, limb=16)
        items.append(step_item(cub, [('c2_cm', r, 1, 64, 16, 2, FILL_BF16)], 3.0, salvage=True))
        index.append(('cg2err_M%dN%d' % (M, N), [dict(rows=[(r, m)])]))
    # item 8: CORE 4 safe sections (2 steps)
    items.append(step_item(cub, [('cbt2', [w for r in CBT_SAFE_A for w in r], 1, 256 * G, 16, G, FILL_BF16),
                                 ('cbt2', [w for r in CBT_SAFE_B for w in r], 1, 256 * G, 16, G, FILL_BF16)], 6.0, salvage=True))
    index.append(('core4_safe', [dict(rows=CBT_SAFE_A), dict(rows=CBT_SAFE_B)]))
    # items 9, 10: UTCBAR.MULTICAST outside a cluster, mask 1 / mask 0x80000000 (grid 1, one per item)
    for nm, rows in (('core4_mcast_mask1', CBT_D1), ('core4_mcast_mask80000000', CBT_D80)):
        items.append(step_item(cub, [('cbt2', [w for r in rows for w in r], 1, 256, 16, 1, FILL_BF16)], 3.0, salvage=True))
        index.append((nm, [dict(rows=rows)]))
    return items, index

def validate(items, index):
    """CPU checks: cfg sizes, k fields, value expectations exactly representable, binder words, item size."""
    for form, kind, shapes, ts, ws in C1:
        rows, metas, fills = cm_rows(form, kind, shapes, ts, ws)
        for r, m in zip(rows, metas):
            assert len(r) == 16
            ks = [r[13] & 0xffff, r[13] >> 16, r[15] & 0xffff, r[15] >> 16]
            assert [k for k in ks if k] == m['ks'], (ks, m)
            want = m['nmma'] * m['expect']
            assert want < 2 ** 24 and float(int(want)) == want, (m, want)       # exact in fp32
            assert (r[0] >> 24) & 0x1f == m['M'] >> 4 and ((r[0] >> 17) & 0x3f) == m['N'] >> 3
    for r, m in C2_MC + C2_M1 + C2_NM:
        assert len(r) == 32 and r[16] == m['mask'] and r[17] == m['mode'] and r[19] == 3
        assert (r[0] >> 24) & 0x1f == m['M'] >> 4
    for r in CBT_SAFE_A + CBT_SAFE_B + CBT_D1 + CBT_D80:
        assert len(r) == 32 and r[20] == 0x80000000 and r[21] == 0
    assert CBT_D1[0][18] == 1 and CBT_D80[0][18] == 0x80000000
    sz = len(json.dumps(items))
    print('items', len(items), 'json bytes %.1f MB' % (sz / 1e6), 'steps', [len(i['plan']['steps']) for i in items])
    assert sz < 38e6

def words(r, idx):
    if r.get('outputs') and len(r['outputs']) > idx:
        return 'ok', u32s(fetch(r['outputs'][idx]))
    env = r.get('error_envelope') or {}
    sv = r.get('salvage') or env.get('salvage')
    msg = 'ERR ' + str(r.get('error'))[:300] + ' code=' + str(env.get('code') or r.get('code'))
    if sv and sv.get('snapshots'):
        try:
            outs = sv['snapshots'][-1]['outputs']
            for o in outs:
                if o.get('index') == idx: return 'HANG(salvaged) ' + msg, u32s(fetch(o))
        except Exception as ex:
            return msg + ' salvage_err ' + str(ex)[:100], None
    return msg, None

def q(v):
    v = sorted(v)
    return dict(n=len(v), min=v[0], p50=v[len(v) // 2], max=v[-1]) if v else None

def lsq(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs); sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx; a = my - b * mx
    return b, a, max(abs(y - (a + b * x)) for x, y in zip(xs, ys))

def dec_cm(W, sm):
    rows, metas = sm['rows'], sm['metas']; nc = len(rows); out = []
    for ci, (row, m) in enumerate(zip(rows, metas)):
        recs = [W[64 * (b * nc + ci): 64 * (b * nc + ci) + 64] for b in range(G)]
        o = dict(m); o['nsm'] = len(set(x[63] for x in recs)); o['bad'] = sum(x[60] for x in recs)
        o['d0'] = sorted(set(hex(x[61]) for x in recs))[:3]; o['dN'] = sorted(set(hex(x[62]) for x in recs))[:3]
        o['want'] = hex(f32bits(m['nmma'] * m['expect'])); o['lat'] = {}
        for p, k in enumerate(m['ks']):
            f = lambda j: q([x[4 * (3 * p + rr) + j] for x in recs for rr in range(3)])
            o['lat'][k] = dict(mma_issue=f(0), commit_issue=f(1), commit_to_arrive=f(2), total=f(3),
                               cta0_reps=[[recs[0][4 * (3 * p + rr) + j] for j in range(4)] for rr in range(3)],
                               rep0=dict(total=q([x[3] for x in recs]) if False else q([x[4 * (3 * p) + 3] for x in recs])))
        out.append(o)
    return out

def dec_c2(W, rows):
    nc = len(rows); out = []
    for ci, (row, m) in enumerate(rows):
        recs = [W[64 * (b * nc + ci): 64 * (b * nc + ci) + 64] for b in range(len(W) // (64 * nc))]
        recs = [x for x in recs if any(x)]
        o = dict(m); o['nclusters'] = len(recs)
        if not recs: out.append(o); continue
        o.update(r0_ok=q([x[48] for x in recs]), back_ok=q([x[49] for x in recs]), r1_ok=q([x[50] for x in recs]),
                 r1_iters=q([x[51] for x in recs]), bad0=sum(x[56] for x in recs), bad1=sum(x[57] for x in recs),
                 d0_r0=sorted(set(hex(x[58]) for x in recs))[:3], d0_r1=sorted(set(hex(x[59]) for x in recs))[:3],
                 nmma_dev=sorted(set(x[60] for x in recs)), want=hex(f32bits(16.0 * m['nmma'])))
        o['lat'] = {}
        for p, k in enumerate(m['ks']):
            if not k: continue
            f = lambda j: q([x[4 * (3 * p + rr) + j] for x in recs for rr in range(3)])
            o['lat'][0 if k == 0xffff else k] = dict(mma_issue=f(0), commit_issue=f(1), commit_to_own_bar=f(2), commit_to_back_roundtrip=f(3),
                                                     cl0_reps=[[recs[0][4 * (3 * p + rr) + j] for j in range(4)] for rr in range(3)])
        out.append(o)
    return out

DLIST = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24]
def dec_cbt(W, nctas):
    recs = [W[256 * b: 256 * b + 256] for b in range(nctas)]
    recs = [x for x in recs if x[255] == 0xcb7] or recs
    o = dict(nctas=len(recs), nsm=len(set(x[254] for x in recs)), bad=sum(x[251] for x in recs), d0=sorted(set(hex(x[252]) for x in recs))[:3])
    if any(x[0] for x in recs):
        A = {}
        for u, U in enumerate((16, 32, 64)):
            A[U] = dict(issue=[q([x[6 * u + 2 * r] for x in recs]) for r in range(3)], drained=[q([x[6 * u + 2 * r + 1] for x in recs]) for r in range(3)])
        A['stamped_32'] = dict(stamps_med=[st.median([x[17 + k] for x in recs]) for k in range(1, 33)],
                               cta0=[recs[0][17 + k] for k in range(1, 33)], final_arrival=q([x[51] for x in recs]))
        o['A'] = A
    if any(x[64] for x in recs):
        o['B'] = dict(mode0_replica=[q([x[64 + 2 * r] for x in recs]) for r in range(2)],
                      mode6_replica=[q([x[68 + 2 * r] for x in recs]) for r in range(2)],
                      dist={d: dict(issue=[q([x[72 + 4 * i + 2 * r] for x in recs]) for r in range(2)],
                                    arrive=[q([x[73 + 4 * i + 2 * r] for x in recs]) for r in range(2)]) for i, d in enumerate(DLIST)})
    if any(x[128] or x[129] for x in recs):
        C = {}
        for j, nm in enumerate(('MMA_CB_CB_count1', 'MMA_CB_count1', 'MMA_CB_CB_count2', 'CB_CB_count1_noMMA')):
            b = 128 + 24 * j
            C[nm] = dict(word_before=sorted(set('%08x_%08x' % (x[b + 1], x[b]) for x in recs))[:4],
                         word_after=sorted(set('%08x_%08x' % (x[b + 17], x[b + 16]) for x in recs))[:4],
                         nchg=q([x[b + 2] for x in recs]),
                         changes_cta0=[(recs[0][b + 3 + 3 * c], '%08x_%08x' % (recs[0][b + 5 + 3 * c], recs[0][b + 4 + 3 * c])) for c in range(min(4, recs[0][b + 2]))],
                         change_t=[q([x[b + 3 + 3 * c] for x in recs if x[b + 2] > c]) for c in range(4)],
                         change_words=[sorted(set('%08x_%08x' % (x[b + 5 + 3 * c], x[b + 4 + 3 * c]) for x in recs if x[b + 2] > c))[:4] for c in range(4)],
                         poll_loop_cy=q([x[b + 15] for x in recs]),
                         ok_wait_parity1=sorted(set(x[b + 18] for x in recs)), iters_parity1=q([x[b + 19] for x in recs]),
                         ok_wait_parity0=sorted(set(x[b + 20] for x in recs)), iters_parity0=q([x[b + 21] for x in recs]),
                         cbs_issued=q([x[b + 22] for x in recs]))
        C['mapping'] = {lab: sorted(set('%08x_%08x' % (x[224 + 2 * i + 1], x[224 + 2 * i]) for x in recs))[:3]
                        for i, lab in enumerate(('init1', 'init2', 'init3', 'init5', 'init42', 'init1048575'))}
        C['mapping']['init3_after_1_arrive'] = sorted(set('%08x_%08x' % (x[237], x[236]) for x in recs))[:3]
        C['mapping']['init1_after_1_arrive'] = sorted(set('%08x_%08x' % (x[239], x[238]) for x in recs))[:3]
        o['C'] = C
    if any(x[240] or x[243] for x in recs):
        o['D'] = dict(issue=q([x[240] for x in recs]), ok=sorted(set(x[241] for x in recs)), t_end=q([x[242] for x in recs]),
                      word_before=sorted(set('%08x_%08x' % (x[244], x[243]) for x in recs)), word_after=sorted(set('%08x_%08x' % (x[246], x[245]) for x in recs)))
    return o

def decode(raw, index):
    out = dict(artifact=art, submission=raw.get('_submission_id'), modal_wait_s=raw.get('modal_wait_s'), cells={})
    for (nm, sms), r in zip(index, raw['results']):
        cell = dict(ok=r.get('ok'), error=str(r.get('error'))[:400] if r.get('error') else None,
                    code=(r.get('error_envelope') or {}).get('code'), steps=[])
        for si, sm in enumerate(sms):
            stt, W = words(r, 3 * si + 1)
            s = dict(status=stt)
            if W is not None:
                try:
                    if nm == 'core1': s['rows'] = dec_cm(W, sm)
                    elif nm.startswith('core2') or nm.startswith('cg2err'): s['rows'] = dec_c2(W, sm['rows'])
                    else: s['cbt'] = dec_cbt(W, len(W) // 256)
                except Exception as ex:
                    s['decode_error'] = repr(ex)
            cell['steps'].append(s)
        out['cells'][nm] = cell
    return out

if __name__ == '__main__':
    P = json.load(open(art + '.patches.json'))['all']
    cub, sha = get_patched_cubin(art, 'cbt2', P['patch_id'], P['sha'])
    print('cubin bytes', len(base64.b64decode(cub)), sha)
    items, index = build(cub)
    validate(items, index)
    if DRY: sys.exit(0)
    print('GPU spent before', gpu_spent())
    raw = run_batch(items, label='p06')
    json.dump(raw, open(f'raw_p06_{tag}.json', 'w'))
    if 'results' not in raw:
        print('NO RESULTS', json.dumps(raw)[:3000]); sys.exit(1)
    out = decode(raw, index); out['cubin_sha'] = sha; out['patch'] = P
    json.dump(out, open(f'res_p06_{tag}.json', 'w'), indent=1, default=str)
    print('GPU spent after', gpu_spent())
    for nm, c in out['cells'].items():
        print(nm, c['ok'], c['code'], (c['error'] or '')[:160], [s['status'][:60] for s in c['steps']])
