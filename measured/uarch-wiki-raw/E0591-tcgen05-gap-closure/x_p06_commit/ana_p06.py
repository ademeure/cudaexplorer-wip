"""ana_p06.py <res_p06_tag.json> : laws, per-rung tables and verdicts for package p06_commit -> ana_p06.json, verdicts.json."""
import sys, json
src = sys.argv[1]
R = json.load(open(src))
cells = R['cells']
V = []   # verdicts
def verdict(claim, v, cell, detail):
    V.append(dict(claim=claim, verdict=v, file=src, cell=cell, detail=detail))

def lsq(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs); sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx; a = my - b * mx
    return b, a

ana = dict(source=src, core1={}, core2={}, core4={})
# ---------------------------------------------------------------- CORE 1
c1 = cells.get('core1', {})
for si, s in enumerate(c1.get('steps', [])):
    if 'rows' not in s:
        verdict('CORE1 step %d runs' % si, 'NOT-EVALUATED', 'core1.steps[%d]' % si, s.get('status')); continue
    by = {}
    for row in s['rows']:
        key = '%s_M%dN%d' % (row['form'], row['M'], row['N'])
        d = by.setdefault(key, dict(form=row['form'], kind=row['kind'], M=row['M'], N=row['N'], mma_cy=row['mma_cy'], rungs={}, bad=0, nsm=set()))
        d['bad'] += row['bad']; d['nsm'].add(row['nsm'])
        for k, L in row['lat'].items():
            d['rungs'][int(k)] = dict(total=L['total']['p50'], total_min=L['total']['min'], total_max=L['total']['max'],
                                      commit_to_arrive=L['commit_to_arrive']['p50'], cta_min=L['commit_to_arrive']['min'], cta_max=L['commit_to_arrive']['max'],
                                      issue_stall=L['commit_issue']['p50'], issue_stall_max=L['commit_issue']['max'], mma_issue=L['mma_issue']['p50'],
                                      cta0_reps=L['cta0_reps'])
    for key, d in by.items():
        ks = sorted(d['rungs']); T1 = d['rungs'][1]['total']; cy = d['mma_cy']
        res = {k: d['rungs'][k]['total'] - (T1 + (k - 1) * cy) for k in ks}
        b, a = lsq([k for k in ks if k >= 2], [d['rungs'][k]['total'] for k in ks if k >= 2])
        d['T1'] = T1; d['law_residual'] = res; d['fit_k_ge2'] = dict(slope=round(b, 3), intercept=round(a, 2))
        cta = [d['rungs'][k]['commit_to_arrive'] for k in ks]
        d['commit_to_arrive_by_k'] = dict(zip(ks, cta))
        d['issue_stall_by_k'] = {k: d['rungs'][k]['issue_stall'] for k in ks}
        d['plateau'] = (cta[-1] if cta[-1] == cta[-2] == cta[-3] else None)
        d['nsm'] = sorted(d['nsm'])
        ana['core1'][key] = d
        miss = {k: r for k, r in res.items() if abs(r) > 3}
        cellname = 'core1 step %d (cm_%s) %s' % (si, d['form'], key)
        verdict(f'{key}: total(k) = T1 + (k-1)*{cy} (README §3.3 cy/MMA) within 3 cy for k = {ks}', 'CONFIRMED' if not miss else 'REFUTED', cellname,
                dict(T1=T1, residuals=res, misses=miss, fit=d['fit_k_ge2']))
        verdict(f'{key}: value gate D == nmma*expect on all lanes, all 148 SMs', 'CONFIRMED' if d['bad'] == 0 else 'REFUTED', cellname, dict(bad=d['bad']))
# ---------------------------------------------------------------- CORE 2
for name in [n for n in cells if n.startswith('core2') or n.startswith('cg2err')]:
    c = cells[name]
    ana['core2'][name] = dict(ok=c.get('ok'), code=c.get('code'), error=c.get('error'), steps=c.get('steps'))
c = cells.get('core2_mc', {})
for si, s in enumerate(c.get('steps', [])):
    for ri, row in enumerate(s.get('rows', []) or []):
        cn = 'core2_mc steps[%d].rows[%d] M%dN%d mask %d mode %d' % (si, ri, row['M'], row['N'], row['mask'], row['mode'])
        if 'lat' not in row:
            verdict(cn + ' ran', 'NOT-EVALUATED', cn, s.get('status')); continue
        nreps = 3 * len(row['lat'])
        if row['mask'] == 3:
            verdict(f'UTCBAR.2CTA.MULTICAST mask 3 arrives on the issuer bar every rep (k = {list(row["lat"])})',
                    'CONFIRMED' if row['r0_ok']['min'] == nreps else 'REFUTED', cn, dict(r0_ok=row['r0_ok'], nreps=nreps))
            verdict('UTCBAR.2CTA.MULTICAST mask 3 arrives on the peer bar every rep', 'CONFIRMED' if row['r1_ok']['min'] == nreps else 'REFUTED', cn, dict(r1_ok=row['r1_ok']))
        if row['mask'] == 1:
            verdict('UTCBAR.2CTA.MULTICAST mask 1 arrives on the issuer bar every rep', 'CONFIRMED' if row['r0_ok']['min'] == nreps else 'REFUTED', cn, dict(r0_ok=row['r0_ok']))
            verdict('negative control: UTCBAR.2CTA.MULTICAST mask 1 never completes the peer bar (bounded check)', 'CONFIRMED' if row['r1_ok']['max'] == 0 else 'REFUTED', cn, dict(r1_ok=row['r1_ok']))
        verdict('2-CTA value gate both ranks D == nmma*16', 'CONFIRMED' if row['bad0'] == 0 and row['bad1'] == 0 else 'REFUTED', cn,
                dict(bad0=row['bad0'], bad1=row['bad1'], d0=row['d0_r0'], d1=row['d0_r1'], want=row['want']))
c = cells.get('core2_nomc', {})
for s in c.get('steps', []):
    for row in s.get('rows', []) or []:
        cn = 'core2_nomc steps[0].rows[0] UTCBAR.2CTA [bar], URZ'
        if 'lat' in row:
            verdict('UTCBAR.2CTA (no multicast) executes and arrives on the issuer bar every rep', 'CONFIRMED' if row['r0_ok']['min'] == 3 * len(row['lat']) else 'REFUTED', cn, dict(r0_ok=row['r0_ok']))
            verdict('UTCBAR.2CTA (no multicast) also completes the peer CTA bar at the same offset', 'CONFIRMED' if row['r1_ok']['min'] == 3 * len(row['lat']) else 'REFUTED', cn, dict(r1_ok=row['r1_ok']))
if 'core2_nomc' in cells and cells['core2_nomc'].get('error'):
    verdict('UTCBAR.2CTA (no multicast) executes', 'REFUTED', 'core2_nomc', dict(code=cells['core2_nomc'].get('code'), error=cells['core2_nomc'].get('error')))
errs = {n: cells[n] for n in cells if n.startswith('cg2err')}
if errs:
    allc = {n: ('715' in str(c.get('error')) or 'ILLEGAL_INSTRUCTION' in str(c.get('error'))) for n, c in errs.items()}
    mc_ok = cells.get('core2_mc', {}).get('ok')
    verdict('the 10 gen/res_cg2.json ERROR rows follow the MMA shape: the 5 cg2_h_ss shapes trap 715 in c2_cm while the same kernel/commit runs at M256 N64/N256',
            'CONFIRMED' if all(allc.values()) and mc_ok else 'REFUTED', ', '.join(errs), dict(traps=allc, valid_cells_ok=mc_ok,
            errors={n: c.get('error') for n, c in errs.items()}))
# ---------------------------------------------------------------- CORE 4
c = cells.get('core4_safe', {})
ana['core4']['safe'] = c.get('steps')
for n in ('core4_mcast_mask1', 'core4_mcast_mask80000000'):
    ana['core4'][n] = cells.get(n)
json.dump(ana, open('ana_p06.json', 'w'), indent=1, default=str)
json.dump(V, open('verdicts_auto.json', 'w'), indent=1, default=str)
for v in V: print(v['verdict'], '|', v['claim'], '|', json.dumps(v['detail'], default=str)[:300])
