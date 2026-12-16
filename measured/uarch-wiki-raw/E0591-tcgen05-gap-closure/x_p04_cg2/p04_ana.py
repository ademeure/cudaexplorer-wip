"""p04_ana.py: score res_A.json / res_B.json against the pre-registered predictions (prereg.json); writes ana.json and verdicts.json."""
import json, statistics, collections, os
D = '<scratch>/tc5/x_p04_cg2'
R = {}
for b in ('A', 'B'):
    if os.path.exists(f'{D}/res_{b}.json'): R[b] = json.load(open(f'{D}/res_{b}.json'))['summ']
BS = {'mxf8', 'mxf4', 'nvf4'}
med = statistics.median

def refit_m128(N): return max(N / 4, 16 + N / 8 + (1 if N <= 96 else 0))
def old_m128(N): return max(17 + N / 8, N / 4)
def old_m256(N): return max(39, 35 + N / 8, N / 2)
def table_m256(N, kind):
    t = {16: 39, 32: 39, 48: 41, 64: 43.337 if kind in BS else 43, 80: 46 if kind in BS else 45.337, 96: 49.332, 112: 56, 128: 64}
    return t.get(N, N / 2)
def ts_law(M, N): return max(12, N / 2) if M == 256 else max(13, 10 + N / 8, N / 4)
def tol(x): return 0.01 if abs(x - round(x)) < 1e-6 else 0.05
CAND = {'TS N/2': lambda M, N, k: N / 2,
        'SS M128 L1 max(39,N/2)': lambda M, N, k: max(39, N / 2),
        'SS M128 L1b max(39,31+N/8,N/2)': lambda M, N, k: max(39, 31 + N / 8, N / 2),
        'SS M256 L2 max(51|52,N/2)': lambda M, N, k: max(52 if k in BS else 51, N / 2),
        'SS M256 L2b max(51|52,43+N/8,N/2)': lambda M, N, k: max(52 if k in BS else 51, 43 + N / 8, N / 2)}
def cid(o): return f"{o['kind']} M{o['M']} N{o['N']} {'TS' if o.get('ts') else 'SS'}{' sp' if o.get('sparse') else ''} [{o['tag']}]"

ana = dict(gpu_uuid={}, b=[], c=[], ctl=[], legality=[], slow={}, gate_fail=[], errors=[])
V = []
for b, S in R.items():
    ana['gpu_uuid'][b] = sorted(set(o.get('gpu_uuid') for o in S if o.get('gpu_uuid')))
    for o in S:
        f = f'res_{b}.json'
        if 'error' in o:
            ana['errors'].append(dict(batch=b, cell=cid(o), func=o.get('func'), error=o['error'][:160], iso=o.get('iso')))
        # gate for 2-CTA cells that ran
        if o.get('form', '').startswith('cg2b') and 'error' not in o:
            g = dict(bad_val=[o['bad_val_r0'], o['bad_val_r1']], bad_sent=[o['bad_sent_r0'], o['bad_sent_r1']], nmma_ok=o['nmma_ok'], tag_ok=o['tag_ok'],
                     v_cl0=o['v_cl0'])
            o['_gate'] = g
            if not o['tag'].startswith(('ctl_', 'skip1_M')) and (any(g['bad_val']) or any(g['bad_sent']) or not o['nmma_ok'] or not o['tag_ok']):
                ana['gate_fail'].append(dict(batch=b, cell=cid(o), gate=g))
# ---- 4b ----
hits = collections.Counter(); n = collections.Counter(); miss = []
for b, S in R.items():
    for o in S:
        if not o.get('tag', '').startswith('b_') or 'error' in o: continue
        M, N, k, ts = o['M'], o['N'], o['kind'], o.get('ts')
        if ts: fam, L = f'TS M{M}', ts_law(M, N)
        elif M == 128: fam, L = 'SS M128 refit', refit_m128(N)
        else: fam, L = 'SS M256 table', table_m256(N, k)
        ok = abs(o['cy'] - L) <= tol(L); n[fam] += 1; hits[fam] += ok
        oldL = None if ts else (old_m128(N) if M == 128 else old_m256(N))
        row = dict(batch=b, kind=k, M=M, N=N, ts=bool(ts), tag=o['tag'], cy=round(o['cy'], 4), cy_min=round(o['cy_min'], 4), cy_max=round(o['cy_max'], 4),
                   issue_cy=round(o['issue_cy'], 4), pred=L, fam=fam, hit=ok, old_law=oldL, old_hit=None if oldL is None else abs(o['cy'] - oldL) <= 0.01,
                   ladder=o['ladder_mma'], rung_done_med=o['rung_done_med'], rung_issue_med=o['rung_issue_med'], rung_done_r1_med=o['rung_done_r1_med'],
                   rung_done_cl0_reps=o['rung_done_cl0_reps'], gate=o['_gate'])
        ana['b'].append(row)
        if not ok: miss.append(f"{fam}: {k} M{M} N{N} cy {o['cy']:.3f} vs {L}")
ana['b_summary'] = {fam: f'{hits[fam]}/{n[fam]}' for fam in n}; ana['b_misses'] = miss
# ---- 4c ----
cand_hits = collections.Counter(); cand_n = collections.Counter(); cand_miss = collections.defaultdict(list)
for b, S in R.items():
    for o in S:
        if not o.get('tag', '').startswith('c_sp') or 'error' in o: continue
        M, N, k, ts = o['M'], o['N'], o['kind'], o.get('ts')
        row = dict(batch=b, kind=k, M=M, N=N, ts=bool(ts), cy=round(o['cy'], 4), cy_min=round(o['cy_min'], 4), cy_max=round(o['cy_max'], 4),
                   issue_cy=round(o['issue_cy'], 4), ladder=o['ladder_mma'], rung_done_med=o['rung_done_med'], rung_issue_med=o['rung_issue_med'],
                   rung_done_r1_med=o['rung_done_r1_med'], rung_done_cl0_reps=o['rung_done_cl0_reps'], gate=o['_gate'], cands={})
        for name, fn in CAND.items():
            if ts != name.startswith('TS'): continue
            if not ts and f'M{M}' not in name: continue
            L = fn(M, N, k); ok = abs(o['cy'] - L) <= 0.01
            row['cands'][name] = (L, ok); cand_n[name] += 1; cand_hits[name] += ok
            if not ok: cand_miss[name].append(f"{k} M{M} N{N} cy {o['cy']:.3f} vs {L}")
        ana['c'].append(row)
ana['c_summary'] = {k: f'{cand_hits[k]}/{cand_n[k]}' for k in cand_n}; ana['c_misses'] = dict(cand_miss)
# ---- controls ----
P = json.load(open(f'{D}/predictions.json'))
pred = {}
for b in P:
    for e in P[b]:
        for c in e['cells']: pred[(b, c['tag'], c['M'], c['N'], c['kind'])] = c['pred']
for b, S in R.items():
    for o in S:
        if not o.get('tag', '').startswith(('ctl_', 'skip1')): continue
        p = pred[(b, o['tag'], o['M'], o['N'], o['kind'])]
        if 'error' in o: ana['ctl'].append(dict(batch=b, cell=cid(o), error=o['error'][:200])); continue
        g = o['_gate']
        okv = g['bad_val'] == [p['bad_val']] * 2; oks = g['bad_sent'] == [p['bad_sent']] * 2
        import struct
        v00 = struct.unpack('<f', struct.pack('<I', g['v_cl0'][0]))[0]
        ana['ctl'].append(dict(batch=b, cell=cid(o), pred_bad_val=p['bad_val'], pred_bad_sent=p['bad_sent'], bad_val=g['bad_val'], bad_sent=g['bad_sent'],
                               nmma_ok=g['nmma_ok'], match=okv and oks, v_lane0_col0=v00, pred_v=p.get('v_lane0_col0'),
                               v_match=abs(v00 - p.get('v_lane0_col0', v00)) < 1e-3))
# ---- legality ----
for b, S in R.items():
    for o in S:
        if not o.get('tag', '').startswith(('a_leg', 'c_sp16')): continue
        r = dict(batch=b, cell=cid(o), func=o.get('func'))
        if 'error' in o: r.update(result='ERROR', error=o['error'][:200], code=('715' if '(715)' in o['error'] else None))
        else:
            r.update(result='RAN', cy=round(o['cy'], 4))
            if o.get('form', '').startswith('cg2b'): r['gate'] = o['_gate']
            else: r['bad'] = o['bad']
        ana['legality'].append(r)
# ---- slow pairs (per batch = per board) ----
for b, S in R.items():
    s2 = [o for o in S if o.get('tag', '').startswith('slow2') and 'error' not in o]
    s1 = [o for o in S if o.get('tag', '').startswith('slow1') and 'error' not in o]
    rep = dict(uuids=sorted(set(o.get('gpu_uuid') for o in s1 + s2)), cells2={}, cells1={})
    slow_sms = set()
    for o in s2:
        sl = [c['slope'] for c in o['per_cluster']]; m = med(sl)
        slow = [(c['smid0'], c['smid1'], c['slope']) for c in o['per_cluster'] if c['slope'] > m + 0.5]
        hi_ic = [(c['smid0'], c['smid1'], c['icpt']) for c in o['per_cluster'] if c['icpt'] > med([x['icpt'] for x in o['per_cluster']]) + 0.5]
        rep['cells2'][o['tag']] = dict(cy=o['cy'], cy_min=o['cy_min'], cy_max=o['cy_max'], median_slope=m, slow_pairs=slow, n_slow=len(slow),
                                       high_icpt_pairs=hi_ic[:40], pairs=[(c['k'], c['smid0'], c['smid1'], c['slope'], c['icpt']) for c in o['per_cluster']],
                                       gate=o['_gate'], rung_done_med=o['rung_done_med'], ladder=o['ladder_mma'])
        if o['tag'] in ('slow2_a', 'slow2_b'): slow_sms |= {x for s0, s1_, _ in slow for x in (s0, s1_)}
    for o in s1:
        per = o['per_cta']; m = med([c['slope'] for c in per])
        bysm = {c['smid']: c['slope'] for c in per}
        dev = [(c['smid'], c['slope']) for c in per if abs(c['slope'] - m) >= 0.5]
        rep['cells1'][o['tag']] = dict(cy=o['cy'], cy_min=o['cy_min'], cy_max=o['cy_max'], median_slope=m, deviating=dev, bad=o['bad'],
                                       at_slow2_sms={sm: bysm.get(sm) for sm in sorted(slow_sms)}, rung_done_med=o['rung_done_med'], ladder=o['ladder_mma'],
                                       per_sm=sorted((c['smid'], c['slope'], c['icpt']) for c in per))
    rep['slow2_sms'] = sorted(slow_sms)
    ana['slow'][b] = rep
json.dump(ana, open(f'{D}/ana.json', 'w'), indent=1)
print('uuids', ana['gpu_uuid']); print('errors', len(ana['errors'])); print('gate_fail', ana['gate_fail'])
print('4b', ana['b_summary']); [print('  MISS', m) for m in miss]
print('4c', ana['c_summary'])
for r in ana['c']: print(f"  sp {r['kind']:5s} M{r['M']} N{r['N']:3d} {'TS' if r['ts'] else 'SS'} cy {r['cy']:8.3f} [{r['cy_min']:.3f},{r['cy_max']:.3f}] iss {r['issue_cy']:.3f} {r['cands']}")
print('ctl'); [print('  ', c) for c in ana['ctl']]
print('legality'); [print('  ', c) for c in ana['legality']]
for b, rep in ana['slow'].items():
    print('slow', b, rep['uuids'], 'slow2 SMs', rep['slow2_sms'])
    for t, c in rep['cells2'].items(): print('   2CTA', t, round(c['cy'], 3), c['cy_min'], c['cy_max'], 'slow', c['slow_pairs'])
    for t, c in rep['cells1'].items(): print('   1CTA', t, round(c['cy'], 3), c['cy_min'], c['cy_max'], 'dev', c['deviating'][:20], 'at', c['at_slow2_sms'])
