"""consolidate res_b0.json + res_b1.json -> res_p03_ws.json (legality table, controls with per-rung data, law scoring,
remaining cells) and verdicts.json. CPU only."""
import sys, json, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p03lib import UNTRIED, law_rate, law_rate_alt, law_lat, law_bkeep, FORM_KIND

R = {t: json.load(open(f'res_{t}.json')) for t in ('b0', 'b1')}
legal, trap_cells, ctl_rows = [], [], []
for tag, d in R.items():
    for rec in d['items']:
        if rec['name'] == 'controls':
            if rec['ok']:
                for o in rec['rows']: o2 = dict(o); o2.update(file=f'raw/raw_{tag}.json', item=rec['item'], submission_id=d['submission_id']); ctl_rows.append(o2)
            continue
        ctl = [o for o in rec['rows'] if o['grp'] == 'inlaunch_ctl']
        un = [o for o in rec['rows'] if o['grp'] == 'untried']
        c = ctl[0] if ctl else {}; u = un[0] if un else {}
        cellrec = dict(form=u.get('form'), M=u.get('M'), N=u.get('N'), file=f'raw/raw_{tag}.json', item=rec['item'], cell=rec['name'],
                       submission_id=d['submission_id'], ok=rec['ok'], error=rec['error'], src=rec['src'],
                       untried_ctas_done=u.get('ctas_done'), untried_status=u.get('status'),
                       inlaunch_ctl=dict(N=c.get('N'), status=c.get('status'), ctas_done=c.get('ctas_done'), cy=c.get('cy'),
                                         single_done=c.get('single_done'), bad=c.get('bad'), v0=c.get('v0'),
                                         ladder_mma=c.get('ladder_mma'), rung_done_med=c.get('rung_done_med'),
                                         rung_issue_med=c.get('rung_issue_med')))
        if rec['ok'] and u.get('status') == 'ran':
            cellrec.update(cy=u['cy'], single_done=u['single_done'], bad=u['bad'], ladder_mma=u['ladder_mma'], rung_done_med=u['rung_done_med'])
            legal.append(cellrec)
        else:
            cellrec['verdict_cell'] = 'TRAP 715' if 'ILLEGAL_INSTRUCTION (715)' in str(rec['error']) else 'ERROR ' + str(rec['error'])[:120]
            trap_cells.append(cellrec)

# law scoring on the controls (in-sample replication; no out-of-sample cell exists)
score = dict(rate=[0, 0, []], rate_alt=[0, 0, []], lat=[0, 0, []], bkeep=[0, 0, []], plain_mm2=[0, 0, []])
for o in ctl_rows:
    if o.get('status') != 'ran' or o['grp'] == 'gate_neg': continue
    if 'mod' in o:
        key, pred = ('bkeep', law_bkeep(o['M'], o['N'])) if o['mod'] == 'bkeep' else ('plain_mm2', law_rate('hws_ss', o['M'], o['N']))
        s = score[key]
        if abs(o['cy'] - pred) < 0.5: s[0] += 1
        else: s[1] += 1; s[2].append(f"{o['form']} {o['mod']} M{o['M']} N{o['N']}: {o['cy']} vs {pred}")
        continue
    for key, f in (('rate', law_rate), ('rate_alt', law_rate_alt)):
        pred = f(o['form'], o['M'], o['N']); s = score[key]
        if abs(o['cy'] - pred) < 0.5: s[0] += 1
        else: s[1] += 1; s[2].append(f"{o['form']} M{o['M']} N{o['N']}: {o['cy']} vs {pred}")
    pred = law_lat(o['form'], o['M'], o['N']); s = score['lat']
    if abs(o['single_done'] - pred) < 0.5: s[0] += 1
    else: s[1] += 1; s[2].append(f"{o['form']} M{o['M']} N{o['N']}: {o['single_done']} vs {pred}")
score = {k: dict(hits=v[0], misses=v[1], miss_list=v[2]) for k, v in score.items()}

tested = {(c['form'], c['M'], c['N']) for c in trap_cells + legal}
remaining = [dict(form=f, M=M, N=N) for f in FORM_KIND for M in (32, 64, 128) for N in UNTRIED if (f, M, N) not in tested]
gate = [o for o in ctl_rows if o['grp'] == 'gate_neg']
E0589_TRIED_HWS_SS = [16, 32, 64, 72, 80, 96, 112, 128, 144, 192, 224, 256]
res = dict(
    package='p03_ws', record='E0590 (follow-up of E0589)', gpu='B200',
    instruments=dict(tc5_mma_all='patch 3 sha 4058496f... (mma_hws_ss/hws_ts/qws_ss/iws_ss)',
                     tc5x_misc2_3='patch 2 sha fbd00dff... (mma_qws_ts/iws_ts)', tc5_mm2='patch 6 sha c8fea136... (mm2_hws_ss_bkeep/plain)',
                     cubin_transport='KernelBox staged refs (refs.json)'),
    batches=[dict(tag=t, file=f'raw/raw_{t}.json', submission_id=d['submission_id'], modal_wait_s=d['modal_wait_s']) for t, d in R.items()],
    untried_cells_tested=len(trap_cells) + len(legal), traps=len(trap_cells), legal_new=legal, trap_cells=trap_cells,
    hws_ss_full_scan=dict(N_all=list(range(8, 257, 8)), tried_E0589=E0589_TRIED_HWS_SS, tried_here=UNTRIED,
                          legal=sorted({c['N'] for c in legal if c['form'] == 'hws_ss'} | {64, 128, 256})),
    gate_negative_control=gate, controls=ctl_rows, law_scoring_in_sample=score,
    remaining_not_evaluated=dict(count=len(remaining), cells=remaining))
json.dump(res, open('res_p03_ws.json', 'w'), indent=1)
print('tested', len(trap_cells) + len(legal), 'traps', len(trap_cells), 'legal', len(legal), 'controls', len(ctl_rows), 'remaining', len(remaining))
for k, v in score.items(): print(k, v['hits'], v['misses'], v['miss_list'])
print('gate_neg', [(g['M'], g['N'], g['bad']) for g in gate])
from collections import Counter
print(Counter((c['form'], c['M']) for c in trap_cells))
print(Counter((c['inlaunch_ctl']['status'], c['inlaunch_ctl']['ctas_done'], c['inlaunch_ctl']['bad'], c['untried_ctas_done'], c['src']) for c in trap_cells))
print(Counter(r['form'] for r in remaining))
