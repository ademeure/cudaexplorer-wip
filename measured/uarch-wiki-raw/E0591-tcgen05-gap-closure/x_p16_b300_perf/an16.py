"""an16.py : package p16 analysis on CPU from res_p16_B300_b*.json / res_p16_B200_b*.json (+ earlier B200 gen/res_*.json and x_b300 data).
Writes an16.json (tables) and verdicts.json; prints the tables."""
import json, os, statistics, glob
SP = '<scratch>/tc5'
src = open('laws.py').read(); exec(src[:src.index('FAMILIES = [')])   # law_dense, law_sparse, F, ts_dense (E0580 laws, unchanged)
def load(lbl):
    return json.load(open(f'res_{lbl}.json')) if os.path.exists(f'res_{lbl}.json') else None
B3 = [load(l) for l in sorted(x[4:-5] for x in glob.glob('res_p16_B300_b*.json'))]
B2 = [load(l) for l in sorted(x[4:-5] for x in glob.glob('res_p16_B200_b*.json'))]
A = {}; V = []
def verdict(claim, v, file, cell, note=''):
    V.append(dict(claim=claim, verdict=v, file=file, cell=cell, note=note))

# ------------------------------------------------ CORE 2: 1-CTA laws on B300
def key(o): return (o.get('form', 'h_ss'), o.get('kind'), o.get('M'), o.get('N'), int(o.get('sparse', 0)))
def cells_of(R, items):
    out = {}
    for it in items:
        for o in (R['items'].get(it) or {}).get('cells', []):
            if 'sbo' in o: continue
            out[key(o)] = o
    return out
ITEMS2 = ['dense', 'sparse_ss', 'sparse_ts', 'smalln', 'sparse_ws', 'trap_mxf8_M64', 'trap_ws_M64N32', 'trap_spws_M64N256']
old200 = {}
for fn in ['res_bf16_ss.json', 'res_fmt_ss.json', 'res_fmt_ts.json', 'res_fmt_ws.json', 'res_sp_ss.json', 'res_sp_ts.json', 'res_sp_wsiso.json']:
    for o in json.load(open(f'{SP}/gen/{fn}'))['summ']:
        o = dict(o); o.setdefault('form', 'h_ss'); o['_file'] = 'gen/' + fn
        old200.setdefault(key(o), o)
if B3:
    R3 = B3[0]; f3 = f"res_{R3['label']}.json"
    c3 = cells_of(R3, ITEMS2)
    c2 = cells_of(B2[0], ITEMS2) if B2 else {}
    f2 = f"res_{B2[0]['label']}.json" if B2 else None
    rows, miss_law, miss_200, miss_old, err3 = [], [], [], [], []
    for k, o in sorted(c3.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        r = dict(cell='%s %s M%d N%d%s' % (k[0], k[1], k[2], k[3], ' sp' if k[4] else ''))
        if 'error' in o:
            r['B300'] = 'ERROR ' + str(o['error'])[:120]; err3.append(r['cell'])
        else:
            law = law_sparse(o) if k[4] else law_dense(o)
            r.update(B300_cy=o['cy'], B300_cy_rng=(o['cy_min'], o['cy_max']), B300_single=o['single_done'], B300_icpt=o['icpt'], B300_bad=o['bad'],
                     law=law, rung_done_med=o['rung_done_med'], ladder=o['ladder_mma'])
            if abs(o['cy'] - law) >= 0.01: miss_law.append(dict(cell=r['cell'], B300=o['cy'], law=law))
        p = c2.get(k)
        if p is not None:
            r['B200_sameday'] = ('ERROR ' + str(p['error'])[:80]) if 'error' in p else dict(cy=p['cy'], single=p['single_done'], icpt=p['icpt'], bad=p['bad'])
            if 'error' not in p and 'error' not in o:
                for fld in ('cy', 'single_done', 'icpt', 'bad'):
                    if abs((o[fld] or 0) - (p[fld] or 0)) >= 0.01: miss_200.append(dict(cell=r['cell'], field=fld, B300=o[fld], B200=p[fld]))
        q = old200.get(k)
        if q is not None:
            r['B200_old'] = ('ERROR ' + str(q['error'])[:80]) if 'error' in q else dict(cy=q['cy'], single=q.get('single_done'), icpt=q.get('icpt'), file=q['_file'])
            if 'error' not in q and 'error' not in o:
                for fld in ('cy', 'single_done', 'icpt'):
                    if q.get(fld) is not None and abs((o[fld] or 0) - q[fld]) >= 0.01: miss_old.append(dict(cell=r['cell'], field=fld, B300=o[fld], B200_old=q[fld], file=q['_file']))
            elif ('error' in q) != ('error' in o):
                miss_old.append(dict(cell=r['cell'], field='legality', B300='error' if 'error' in o else 'ok', B200_old='error' if 'error' in q else 'ok', file=q['_file']))
        rows.append(r)
    n_ok = sum(1 for r in rows if 'B300_cy' in r)
    A['core2'] = dict(file=f3, b200_sameday_file=f2, n_cells=len(rows), n_ok=n_ok, errors=err3, law_misses=miss_law, sameday_misses=miss_200,
                      old_b200_misses=miss_old, n_sameday_compared=sum(1 for r in rows if isinstance(r.get('B200_sameday'), dict) and 'B300_cy' in r),
                      n_old_compared=sum(1 for r in rows if isinstance(r.get('B200_old'), dict) and 'B300_cy' in r), rows=rows,
                      bad_nonzero=[r['cell'] for r in rows if r.get('B300_bad')])
    print(f"CORE2: {len(rows)} cells, ok {n_ok}, errors {err3}")
    print(f"  law misses {len(miss_law)}: {miss_law[:40]}")
    print(f"  same-day B200 misses {len(miss_200)} of {A['core2']['n_sameday_compared']} cells x 4 fields: {miss_200[:40]}")
    print(f"  old B200 misses {len(miss_old)} of {A['core2']['n_old_compared']}: {miss_old[:40]}")
    print(f"  bad != 0: {A['core2']['bad_nonzero']}")

    # ------------------------------------------------ CORE 4 (1): SBO / aliasing
    sbo = [o for o in (R3['items'].get('dense') or {}).get('cells', []) if 'sbo' in o]
    A['core4_sbo'] = [dict(kind=o['kind'], N=o['N'], tag=o['tag'], k96=o['k96'], cy=o.get('cy'), single=o.get('single_done'), bad=o.get('bad'),
                           bad_lanes_cta0=o.get('cta0_bad_lanes_col0'), bad_vals=o.get('cta0_bad_lane_values_f32'), good=o.get('cta0_good_value_f32'),
                           predicted_bad_lanes=o.get('predicted_bad_lanes'), rung_done_med=o.get('rung_done_med'), error=o.get('error')) for o in sbo]
    print('CORE4 SBO:'); [print('  ', x) for x in A['core4_sbo']]
    # ------------------------------------------------ CORE 4 (2-4): mm2
    mm = (R3['items'].get('mm2_main') or {}).get('cells', []) + (R3['items'].get('mm2_smalln') or {}).get('cells', [])
    A['core4_mm2'] = mm
    print('CORE4 mm2 ladders:')
    for o in mm:
        if o.get('role') == 'readback' or 'error' in o: continue
        print('  %-6s %-5s %-6s K%d N=%3d ni=%d cy/MMA/SM %s icpt %s v0_ok %s rungs %s' % (o['form'], o['kind'], o['mod'], 96 if o['k96'] else 64, o['N'], o['nissue'],
              o.get('cy_per_mma_SM'), o.get('icpt_of_rung_med'), o.get('v0_ok'), o.get('rung_ymax_med')))
    for o in mm:
        if o.get('role') == 'readback':
            print('  readback', o['form'], o['mod'], 'K96' if o['k96'] else 'K64', 'col', o['col'], o['expect_why'], o['dump_f32'], o.get('match'), o.get('differs_from_issuer_value'))
        if 'error' in o: print('  ERROR', o.get('form'), o.get('mod'), o.get('N'), o['error'][:150])

# ------------------------------------------------ CORE 6: clock
clk = []
for R in B3 + B2:
    for o in (R['items'].get('clk') or {}).get('cells', []):
        clk.append(dict(gpu=R['gpu'], file=f"res_{R['label']}.json", uuid=R['items']['clk']['uuid'], nvml=R['items']['clk']['clocks'],
                        **{k: v for k, v in o.items() if k != 'cta0'}))
A['core6_clock'] = clk
print('CORE6 clock:')
for c in clk:
    print('  %s %s %-10s GHz med %.5f [%.5f, %.5f] win p1/p99 %.5f/%.5f nmma %s cy/MMA %s D_ok %s/%s nvml %s' % (
        c['gpu'], c['uuid'][:8], c['tag'], c['ghz_total_med'], c['ghz_total_min'], c['ghz_total_max'], c['ghz_window_p1'], c['ghz_window_p99'],
        c['nmma_med'], c['cy_per_mma_med'], c['D_ok_ctas'], c['nctas'], c['nvml']))

# ------------------------------------------------ CORE 7: TMEM repeats
tm = []
for R in B3 + B2:
    it = R['items'].get('tm') or {}
    for o in it.get('cells', []):
        if 'error' in o: continue
        tm.append(dict(gpu=R['gpu'], file=f"res_{R['label']}.json", uuid=it.get('uuid'), **o))
for g in ('B300', 'B200'):     # the E0589 single runs (x_b300), other boards the same day
    for o in json.load(open(f'{SP}/x_b300/res_tm_{g}.json'))['rows']:
        tm.append(dict(gpu=g, file=f'x_b300/res_tm_{g}.json', uuid='15724bb4' if g == 'B300' else 'bf0bbac2', rep='E0589', **{k: v for k, v in o.items() if k != 'gpu'}))
A['core7_tm'] = tm
F7 = ['ld_lat', 'ld_cy_per_op', 'st_lat', 'st_cy_per_op']
print('CORE7 TMEM 32x32b (per cell: values over runs/boards):')
tab = {}
for o in tm:
    for f in F7: tab.setdefault((o['num'], o['nw'], f), {}).setdefault(o['gpu'], []).append((o['uuid'][:8] if o['uuid'] else '?', o['rep'], o[f]))
A['core7_table'] = {f'x{n} nw{nw} {f}': v for (n, nw, f), v in tab.items()}
for (n, nw, f), v in sorted(tab.items()):
    b3 = sorted(x[2] for x in v.get('B300', [])); b2 = sorted(x[2] for x in v.get('B200', []))
    overl = bool(b3 and b2 and min(b3) <= max(b2) and min(b2) <= max(b3))
    print('  x%-2d nw%-2d %-13s B300 %s | B200 %s | ranges overlap: %s' % (n, nw, f, v.get('B300'), v.get('B200'), overl))
json.dump(A, open('an16.json', 'w'), indent=1, default=str)
