"""run_al2.py <ops|tp|cm> <artifact> [tag] : run the gen_al2.py inline-SASS kernels on all 148 SMs of a B200, save the full batch
result (raw_al2_<what>_<tag>.json, volume outputs inlined) and a decoded/summarised result (res_al2_<what>_<tag>.json).
Variant (B = PTX alloc 512 in the prologue, A = none) is read from the artifact's source: rows set C[14] = 0xffff (B) or 0 (A)."""
import sys, json, statistics as st
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, '.')
from kbrun import item, run_batch, fetch, u32s, get_patched_cubin
from cfglib import cfg, f32bits
from kinds import KINDS, cell as kcell

what, art = sys.argv[1], sys.argv[2]
tag = sys.argv[3] if len(sys.argv) > 3 else art
P = json.load(open(art + '.patches.json'))['all']
FUNC = {'ops': 'a2_ops', 'tp': 'a2_tp', 'cm': 'a2_cm', 'opsdly': 'a2_ops', 'share': 'a2_ops', 'opsnop': 'a2_ops'}[what]
cub, sha = get_patched_cubin(art, FUNC, P['patch_id'], P['sha'])
NOALLOC = art in ('tc5x_alloc_6',)
FULL = 0 if NOALLOC else 0xffff
G = 148
M32 = 0xffffffff

def q(v):
    v = sorted(v)
    return dict(n=len(v), min=v[0], p50=v[len(v) // 2], max=v[-1]) if v else None

def lsq(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs); sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx; a = my - b * mx
    return b, a, max(abs(y - (a + b * x)) for x, y in zip(xs, ys))

def mask(n, at=0): return (((1 << n) - 1) << at) & M32

def run_items(items, label):
    raw = run_batch(items, label=label)
    json.dump(raw, open(f'raw_al2_{what}_{tag}.json', 'w'))
    if 'results' not in raw:
        print('NO RESULTS', json.dumps(raw)[:2000]); sys.exit(1)
    return raw

def words_of(r, idx=1):
    if r.get('outputs'): return 'ok', u32s(fetch(r['outputs'][idx]))
    env = r.get('error_envelope') or {}
    sv = r.get('salvage') or env.get('salvage')
    msg = 'ERR ' + str(r.get('error'))[:300] + ' code=' + str(env.get('code') or r.get('code'))
    if sv and sv.get('snapshots'):
        try:
            o = sv['snapshots'][-1]['outputs'][0]
            return 'HANG(salvaged) ' + msg, u32s(fetch(o))
        except Exception as ex:
            return msg + ' salvage_err ' + str(ex)[:100], None
    return msg, None

# ------------------------------------------------------------------------------------------------------------------ ops
OPN = {0: 'FSA', 1: 'AND', 2: 'OR', 3: 'FS', 4: 'NOP', 5: 'REL', 6: 'AND+dly', 7: 'OR+dly'}
def ops_row(ops, dly=0):
    row = [len(ops)] + [0] * 15
    row[13] = dly
    for i, (o, a) in enumerate(ops):
        row[1 + 2 * i] = o; row[2 + 2 * i] = a & M32
    row[14] = FULL; row[15] = 0
    return row

def do_ops_dly():
    cells = []
    for d in (0, 16, 20, 24, 28, 32, 36, 40, 44, 48, 56, 64, 96, 128):
        cells.append((f'and_dly{d}', [(0, 4), (6, ~mask(4))], d))
        cells.append((f'or_dly{d}', [(0, 4), (7, 0x30)], d))
    rows = [ops_row(v, d) for _, v, d in cells]
    items = [item(cub, FUNC, [w for r in rows for w in r], len(rows), [0, 0, 0], grid=G, block=32, smem=122880, timeout=10.0)]
    raw = run_items(items, 'al2opsdly')
    stt, W = words_of(raw['results'][0])
    out = dict(func=FUNC, artifact=art, cubin_sha=sha, patch=P, submission=raw.get('_submission_id'), status=stt, cells={})
    nc = len(rows)
    for ci, (nm, ops, d) in enumerate(cells):
        recs = [W[64 * (b * nc + ci): 64 * (b * nc + ci) + 64] for b in range(G)]
        i = 1
        out['cells'][nm] = dict(dly_req=d, actual_gap=q([x[6 * i] for x in recs]), t2_t0=q([x[6 * i + 1] for x in recs]),
                                value=sorted(set(hex(x[6 * i + 2]) for x in recs)), fsa_val=sorted(set(hex(x[2]) for x in recs)),
                                fsa_ok=sorted(set(x[3] for x in recs)))
    json.dump(out, open(f'res_al2_opsdly_{tag}.json', 'w'), indent=1)
    for nm, o in out['cells'].items():
        print(f"{nm:12s} gap {o['actual_gap']['min']},{o['actual_gap']['p50']},{o['actual_gap']['max']} value {o['value']} fsa {o['fsa_val']} {o['fsa_ok']}")

def do_ops_nop():
    NN = {8: 16, 9: 20, 10: 24, 11: 28, 12: 32, 13: 36, 14: 40, 15: 18, 16: 22, 17: 26}
    cells = [(f'and_{n}nop', [(0, 4), (code, ~mask(4))]) for code, n in sorted(NN.items(), key=lambda kv: kv[1])]
    rows = [ops_row(v) for _, v in cells]
    items = [item(cub, FUNC, [w for r in rows for w in r], len(rows), [0, 0, 0], grid=G, block=32, smem=122880, timeout=10.0)]
    raw = run_items(items, 'al2opsnop')
    stt, W = words_of(raw['results'][0])
    out = dict(func=FUNC, artifact=art, cubin_sha=sha, patch=P, submission=raw.get('_submission_id'), status=stt, cells={},
               note='op = FSA 4 (bitmap 0xf), then AND ~0xf; N NOPs; MOV of the AND destination; value 0xf = old bitmap visible, 0x0 = stale')
    nc = len(rows)
    for ci, (nm, ops) in enumerate(cells):
        recs = [W[64 * (b * nc + ci): 64 * (b * nc + ci) + 64] for b in range(G)]
        out['cells'][nm] = dict(nops=NN[ops[1][0]], t2_t0=q([x[6 + 1] for x in recs]), value=sorted(set(hex(x[6 + 2]) for x in recs)),
                                n_correct=sum(x[6 + 2] == 0xf for x in recs))
    json.dump(out, open(f'res_al2_opsnop_{tag}.json', 'w'), indent=1)
    for nm, o in out['cells'].items(): print(f"{nm:10s} t2-t0 {o['t2_t0']['min']},{o['t2_t0']['p50']},{o['t2_t0']['max']} value {o['value']} correct {o['n_correct']}/148")

def do_ops_share():
    # variant A (no EIATTR 0x4f) => no alloc-permit gating; 96 KiB dynamic smem => 2 co-resident CTAs per SM (grid 296)
    progs = [('share_fsa8', [(4, 0), (0, 8), (4, 0), (4, 0), (4, 0), (4, 0)]), ('share_fsa16', [(4, 0), (0, 16), (4, 0), (4, 0), (4, 0), (4, 0)]),
             ('share_fsa1x4', [(0, 1), (0, 1), (0, 1), (0, 1), (4, 0), (4, 0)])]
    items = []
    for nm, ops in progs:
        rows = [ops_row(ops)]
        items.append(item(cub, FUNC, rows[0], 1, [0, 0, 0], grid=296, block=32, smem=98304, timeout=8.0, res_words=64 * 296))
    raw = run_items(items, 'al2share')
    out = dict(func=FUNC, artifact=art, cubin_sha=sha, patch=P, submission=raw.get('_submission_id'), cells={})
    from collections import defaultdict, Counter
    for (nm, ops), r in zip(progs, raw['results']):
        stt, W = words_of(r)
        if W is None: out['cells'][nm] = dict(status=stt); continue
        recs = [W[64 * b: 64 * b + 64] for b in range(296)]
        persm = defaultdict(list)
        for x in recs: persm[x[63]].append(x)
        pat = Counter()
        for sm, xs in persm.items():
            key = tuple(sorted(tuple((hex(x[6 * i + 2]), x[6 * i + 3]) for i, (o, a) in enumerate(ops) if o == 0) for x in xs))
            pat[str(key)] += 1
        out['cells'][nm] = dict(status=stt, ctas_per_sm=dict(Counter(len(v) for v in persm.values())), per_sm_patterns=dict(pat.most_common(8)),
                                fsa_result_cy=q([x[6 * i + 1] for x in recs for i, (o, a) in enumerate(ops) if o == 0]))
    json.dump(out, open(f'res_al2_share_{tag}.json', 'w'), indent=1)
    print(json.dumps(out['cells'], indent=1))

def do_ops():
    progs = {}
    for n in (1, 2, 4, 8, 16):
        progs[f'lat_{32 * n}col'] = [(0, n), (1, ~mask(n)), (0, n), (1, ~mask(n)), (4, 0), (0, n)]
    progs['fail'] = [(0, 16), (0, 1), (0, 16), (2, 0), (1, 0), (0, 1)]
    progs['align'] = [(0, 1), (0, 2), (0, 1), (0, 4), (0, 1), (0, 8)]
    progs['andor_ret'] = [(0, 4), (2, 0x30), (1, ~1), (2, 0), (1, M32), (1, 0)]
    progs['nop'] = [(4, 0)] * 6
    safe = list(progs.items())
    risky = {'noalign': [(3, 1), (3, 2), (3, 4), (3, 3), (3, 1), (3, 5)],
             'odd_align': [(0, 3), (0, 3), (0, 5), (0, 6), (0, 7), (0, 1)],
             'big': [(0, 17), (0, 32), (0, 1), (4, 0)],
             'zero': [(0, 0), (0, 1), (4, 0)],
             'rel_then_alloc': [(5, 0), (0, 4), (1, 0), (0, 16), (4, 0), (4, 0)],
             'rel_twice': [(5, 0), (5, 0), (0, 1), (4, 0)]}
    cells = [('safe', safe)] + [(k, [(k, v)]) for k, v in risky.items()]
    items = []
    for name, pl in cells:
        rows = [ops_row(v) for _, v in pl]
        items.append(item(cub, FUNC, [w for r in rows for w in r], len(rows), [0, 0, 0], grid=G, block=32, smem=122880,
                          timeout=10.0 if name == 'safe' else 4.0))
    raw = run_items(items, 'al2ops')
    out = dict(func=FUNC, artifact=art, cubin_sha=sha, patch=P, variant='A(noalloc)' if NOALLOC else 'B(ptx alloc 512)',
               submission=raw.get('_submission_id'), cells={})
    for (name, pl), r in zip(cells, raw['results']):
        stt, W = words_of(r)
        if W is None:
            for pn, _ in pl: out['cells'][pn] = dict(status=stt)
            continue
        nc = len(pl)
        for ci, (pn, ops) in enumerate(pl):
            recs = [W[64 * (b * nc + ci): 64 * (b * nc + ci) + 64] for b in range(G)]
            o = dict(status='ok', ops=[(OPN[a], hex(b & M32)) for a, b in ops], per_op=[])
            for i, (op, arg) in enumerate(ops):
                o['per_op'].append(dict(op=OPN[op], arg=hex(arg & M32), issue=q([x[6 * i] for x in recs]),
                                        result=q([x[6 * i + 1] for x in recs]), t2_t1=q([x[6 * i + 5] for x in recs]),
                                        value=sorted(set(hex(x[6 * i + 2]) for x in recs)), ok=sorted(set(x[6 * i + 3] for x in recs))))
            o['preclear_val'] = sorted(set(hex(x[56]) for x in recs)); o['restore_and_val'] = sorted(set(hex(x[57]) for x in recs))
            o['restore_or_val'] = sorted(set(hex(x[58]) for x in recs)); o['nsm'] = len(set(x[63] for x in recs))
            out['cells'][pn] = o
    json.dump(out, open(f'res_al2_ops_{tag}.json', 'w'), indent=1)
    for pn, o in out['cells'].items():
        print('==', pn, o.get('status'), 'pre', o.get('preclear_val'), 'rAND', o.get('restore_and_val'), 'rOR', o.get('restore_or_val'), 'nsm', o.get('nsm'))
        for p in o.get('per_op', []):
            print('   %-4s %-11s issue %s result %s val %s ok %s' % (p['op'], p['arg'], (p['issue']['min'], p['issue']['p50'], p['issue']['max']),
                  (p['result']['min'], p['result']['p50'], p['result']['max']), p['value'][:4], p['ok']))

# ------------------------------------------------------------------------------------------------------------------- tp
def do_tp():
    VN = {0: 'pair', 1: 'fail', 2: 'and', 3: 'or', 4: 'chain', 5: 'fail_rotpred', 6: 'fail_upt', 7: 'succ_upt'}
    cl = []
    for n in (1, 2, 4, 8, 16): cl.append((f'pair_{32 * n}col', 0, n))
    cl += [('fail_n1', 1, 1), ('fail_n16', 1, 16), ('and_noop', 2, 1), ('or_noop', 3, 1)]
    if VARIANT5: cl += [('fail_rotpred_n1', 5, 1), ('fail_rotpred_n16', 5, 16)]
    if VARIANT6: cl += [('fail_upt_n1', 6, 1), ('fail_upt_n16', 6, 16), ('succ_upt_n1', 7, 1)]
    for n in (1, 4, 16): cl.append((f'chain_{32 * n}col', 4, n))
    rows = []
    for nm, v, n in cl:
        r = [0] * 16; r[0] = v; r[1] = n; r[2] = mask(n); r[13] = 1 | (2 << 8) | (4 << 16) | (8 << 24); r[14] = FULL; r[15] = 0
        rows.append(r)
    items = [item(cub, FUNC, [w for r in rows for w in r], len(rows), [0, 0, 0], grid=G, block=32, smem=122880, timeout=10.0)]
    raw = run_items(items, 'al2tp')
    stt, W = words_of(raw['results'][0])
    out = dict(func=FUNC, artifact=art, cubin_sha=sha, patch=P, variant='A(noalloc)' if NOALLOC else 'B(ptx alloc 512)',
               submission=raw.get('_submission_id'), status=stt, cells={})
    if W is None:
        json.dump(out, open(f'res_al2_tp_{tag}.json', 'w'), indent=1); print(stt); return
    nc = len(rows)
    for ci, (nm, v, n) in enumerate(cl):
        recs = [W[64 * (b * nc + ci): 64 * (b * nc + ci) + 64] for b in range(G)]
        ops_per_it = 16
        xs = [ops_per_it * it for it in (1, 2, 4, 8)]
        slopes_done, slopes_iss, icpts, resid = [], [], [], []
        for x in recs:
            done = [st.median([x[2 * (3 * p + r) + 1] for r in range(3)]) for p in range(4)]
            iss = [st.median([x[2 * (3 * p + r)] for r in range(3)]) for p in range(4)]
            b, a, rs = lsq(xs, done); slopes_done.append(b); icpts.append(a); resid.append(rs)
            slopes_iss.append(lsq(xs, iss)[0])
        rung_done = [st.median(st.median([x[2 * (3 * p + r) + 1] for r in range(3)]) for x in recs) for p in range(4)]
        rung_iss = [st.median(st.median([x[2 * (3 * p + r)] for r in range(3)]) for x in recs) for p in range(4)]
        out['cells'][nm] = dict(variant=VN[v], n=n, ops_per_rung=xs, rung_done_med=rung_done, rung_issue_med=rung_iss,
                                rung_done_cta0_reps=[[recs[0][2 * (3 * p + r) + 1] for r in range(3)] for p in range(4)],
                                cy_per_op=st.median(slopes_done), cy_min=min(slopes_done), cy_max=max(slopes_done),
                                issue_cy_per_op=st.median(slopes_iss), icpt=st.median(icpts), resid=max(resid),
                                last_val=sorted(set(hex(x[30]) for x in recs))[:4], last_ok=sorted(set(x[31] for x in recs)),
                                restore=sorted(set((hex(x[57]), hex(x[58])) for x in recs))[:3], nsm=len(set(x[63] for x in recs)))
    json.dump(out, open(f'res_al2_tp_{tag}.json', 'w'), indent=1)
    for nm, o in out['cells'].items():
        print(f"{nm:14s} cy/op {o['cy_per_op']:7.3f} [{o['cy_min']:.3f},{o['cy_max']:.3f}] issue {o['issue_cy_per_op']:7.3f} icpt {o['icpt']:7.1f} "
              f"res {o['resid']:5.1f} rungs {o['rung_done_med']} last {o['last_val']} ok {o['last_ok']}")

# ------------------------------------------------------------------------------------------------------------------- cm
def do_cm():
    LIM = int(sys.argv[4]) if len(sys.argv) > 4 else 64
    cells = []
    for (M, N) in ((128, 256), (64, 64), (128, 64)):
        form, fills, meta, base = kcell('bf16', M, N)
        def mk(mode, k=(1, 2, 4, 8), it=(0, 0, 0, 0)):
            r = list(base); r[9] = LIM; r[10] = mode; r[13] = sum(x << (8 * i) for i, x in enumerate(k)); r[8] = sum(x << (8 * i) for i, x in enumerate(it))
            return r
        cells.append((f'M{M}N{N}_lat', fills, [mk(64), mk(64, (3, 16, 32, 64))]))
        cells.append((f'M{M}N{N}_ladders', fills, [mk(16, (0, 0, 0, 0), (1, 2, 4, 8))]))
        if CM2 and M == 128 and N == 256:
            cells.append((f'M{M}N{N}_first', fills, [mk(1)]))
            cells.append((f'M{M}N{N}_dedup', fills, [mk(2)]))
            cells.append((f'M{M}N{N}_cnt2_double', fills, [mk(128)]))
            cells.append((f'M{M}N{N}_cnt2_single_then_empty', fills, [mk(256)]))
            cells.append((f'M{M}N{N}_cnt2_both', fills, [mk(128 | 256)]))
            continue
        if CM2: continue
        if M == 128 and N == 256:
            cells.append((f'M{M}N{N}_waits', fills, [mk(32)]))
            cells.append((f'M{M}N{N}_first', fills, [mk(1)]))
            cells.append((f'M{M}N{N}_dedup', fills, [mk(2)]))
            cells.append((f'M{M}N{N}_double', fills, [mk(4)]))
            cells.append((f'M{M}N{N}_samebar', fills, [mk(8)]))
    items = []
    for nm, fills, rows in cells:
        it = item(cub, FUNC, [w for r in rows for w in r], len(rows), list(fills), grid=G, block=128, smem=98304 + 2048,
                  res_words=128 * len(rows) * G, dump_words=16, timeout=8.0)
        it['salvage'] = {'outputs': [1], 'snapshots': 1, 'interval_s': 0.2}
        items.append(it)
    raw = run_items(items, 'al2cm')
    out = dict(func=FUNC, artifact=art, cubin_sha=sha, patch=P, submission=raw.get('_submission_id'), cells={})
    for (nm, fills, rows), r in zip(cells, raw['results']):
        stt, W = words_of(r)
        if W is None: out['cells'][nm] = dict(status=stt); continue
        nc = len(rows); per = []
        for ci, row in enumerate(rows):
            recs = [W[128 * (b * nc + ci): 128 * (b * nc + ci) + 128] for b in range(G)]
            mode = row[10]; o = dict(mode=mode, nsm=len(set(x[127] for x in recs)), bad=sum(x[124] for x in recs),
                                     d0=sorted(set(hex(x[125]) for x in recs))[:3])
            if mode & 64:
                ks = [(row[13] >> (8 * p)) & 0xff for p in range(4)]
                o['lat'] = {}
                for p, k in enumerate(ks):
                    if not k: continue
                    f = lambda j: q([x[4 * (3 * p + rr) + j] for x in recs for rr in range(3)])
                    o['lat'][k] = dict(mma_issue=f(0), commit_issue=f(1), commit_to_arrive=f(2), total=f(3),
                                       cta0_reps=[[recs[0][4 * (3 * p + rr) + j] for j in range(4)] for rr in range(3)])
            if mode & 1:
                o['first_commit'] = dict(issue=q([x[120] for x in recs]), spin_end=q([x[121] for x in recs]),
                                         ok=sorted(set(x[122] for x in recs)), ok2_first=sorted(set(hex(x[123]) for x in recs)))
            if mode & 2:
                o['dedup'] = dict(issue=q([x[48] for x in recs]), spin_end=q([x[49] for x in recs]), ok=sorted(set(x[50] for x in recs)),
                                  recovery=q([x[51] for x in recs]), ok2=sorted(set(x[52] for x in recs)), iters=q([x[53] for x in recs]))
            if mode & 4:
                o['double_bar_bar2'] = dict(issue1=q([x[56] for x in recs]), issue2=q([x[57] for x in recs]), bar_done=q([x[58] for x in recs]),
                                            bar2_ok=sorted(set(x[59] for x in recs)), bar2_end=q([x[60] for x in recs]), recovery=q([x[61] for x in recs]))
            if mode & 128:
                o['cnt2_double'] = dict(issue2=q([x[64] for x in recs]), ok=sorted(set(x[65] for x in recs)), end=q([x[66] for x in recs]),
                                        iters=q([x[71] for x in recs]))
            if mode & 256:
                o['cnt2_single_then_empty'] = dict(okA_after_one_commit=sorted(set(x[67] for x in recs)), tA=q([x[68] for x in recs]),
                                                   okB_after_empty_commit=sorted(set(x[69] for x in recs)), tB=q([x[70] for x in recs]))
            if mode & 8:
                o['double_same_bar'] = dict(issue1=q([x[64] for x in recs]), issue2=q([x[65] for x in recs]), p_done=q([x[66] for x in recs]),
                                            next_ok=sorted(set(x[67] for x in recs)), end=q([x[68] for x in recs]))
            if mode & 16:
                its = [(row[8] >> (8 * p)) & 0xff for p in range(4)]
                lad = {}
                for key, base_i, per_it, has_done in (('A_mma_commit', 72, 8, True), ('B_mma', 88, 8, True), ('C_commit_only', 104, 16, False)):
                    xs = [per_it * it for it in its]
                    sl_iss, sl_done, rung_iss, rung_done = [], [], [], []
                    for x in recs:
                        if has_done:
                            iss = [st.median([x[base_i + 2 * (2 * p + rr)] for rr in range(2)]) for p in range(4)]
                            dn = [st.median([x[base_i + 2 * (2 * p + rr) + 1] for rr in range(2)]) for p in range(4)]
                            sl_done.append(lsq(xs, dn)[0])
                        else:
                            iss = [st.median([x[base_i + 2 * p + rr] for rr in range(2)]) for p in range(4)]
                        sl_iss.append(lsq(xs, iss)[0])
                    if has_done:
                        rung_iss = [st.median(st.median([x[base_i + 2 * (2 * p + rr)] for rr in range(2)]) for x in recs) for p in range(4)]
                        rung_done = [st.median(st.median([x[base_i + 2 * (2 * p + rr) + 1] for rr in range(2)]) for x in recs) for p in range(4)]
                    else:
                        rung_iss = [st.median(st.median([x[base_i + 2 * p + rr] for rr in range(2)]) for x in recs) for p in range(4)]
                    lad[key] = dict(ops_per_rung=xs, rung_issue_med=rung_iss, rung_done_med=rung_done, issue_slope=st.median(sl_iss),
                                    issue_slope_min=min(sl_iss), issue_slope_max=max(sl_iss),
                                    done_slope=st.median(sl_done) if sl_done else None)
                o['ladders'] = lad
            if mode & 32:
                o['waits'] = dict(fence_alone=q([x[112] for x in recs]), sttm_issue=q([x[113] for x in recs]), fence_after_sttm=q([x[114] for x in recs]),
                                  sttm_fence_ldtm_total=q([x[115] for x in recs]), ldtm_issue=q([x[116] for x in recs]),
                                  ldtm_consume_wait=q([x[117] for x in recs]), ldtm_total=q([x[118] for x in recs]),
                                  readback=sorted(set(hex(x[119]) for x in recs))[:3])
            per.append(o)
        out['cells'][nm] = dict(status=stt, rows=per, expect_per_mma=16.0)
    json.dump(out, open(f'res_al2_cm_{tag}.json', 'w'), indent=1, default=str)
    print(json.dumps(out['cells'], indent=1, default=str)[:20000])

VARIANT5 = art in ('tc5x_alloc_11', 'tc5x_alloc_17')
VARIANT6 = art in ('tc5x_alloc_17',)
CM2 = art in ('tc5x_alloc_12',)
{'ops': do_ops, 'tp': do_tp, 'cm': do_cm, 'opsdly': do_ops_dly, 'share': do_ops_share, 'opsnop': do_ops_nop}[what]()
