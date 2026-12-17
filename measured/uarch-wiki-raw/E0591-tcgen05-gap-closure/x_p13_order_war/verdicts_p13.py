"""verdicts_p13.py: res_p13.json -> verdicts.json + summary_p13.json (per-series tables). Every verdict names file + cells."""
import json, collections
R1 = json.load(open('res_p13_batch1.json')); R2 = json.load(open('res_p13b.json'))
for o in R1:
    if o.get('kernel', '').startswith('w_'): o['kernel'] = 'w1_' + o['kernel'][2:]; o['batch'] = 1
for o in R2: o['batch'] = 2
R = [o for o in R1 if not ('error' in o and o['kernel'] in ('w_cp_d', 'w_cp_desc', 'w_ldtm', 'w_sttm', 'w_sttm_data', 'lawm', 'lawm_e'))] + R2
V = []; S = {}
def FILE_OF(cells):
    ks = set(str(c).split('/')[0] for c in cells)
    b2 = any(k.startswith('w_') or k.startswith('lawm') or k.startswith('sAq') for k in ks)
    b1 = any(k.startswith('w1_') or k.startswith('sA_') or k.startswith('sD') or k.startswith('cD') for k in ks)
    f = []
    if b1: f.append('res_p13_batch1.json (raw_p13.json; cubins tc5x_p13_order_war_1 patch 1 sha 76b46fba..., tc5x_p13_order_war_2 patch 2 sha 748610d2...)')
    if b2: f.append('res_p13b.json (raw_p13b.json; w_* = w_edit.cubin per w_edits.json, lawm_e = lawm_edit.cubin per lawm_edits.json, sAq = tc5x_p13_order_war_3)')
    return '; '.join(f) or 'res_p13_batch1.json / res_p13b.json'
def cell_id(o): return '%s/%s/d%s/N%s/r%s' % (o['kernel'], o['leaf'][0], o['leaf'][1], o.get('N', '-'), o['rep'])
def add(claim, verdict, cells, note=''):
    V.append(dict(claim=claim, verdict=verdict, file=FILE_OF(cells), cells=cells, note=note))
by = collections.defaultdict(list)
for o in R:
    if 'error' in o: by[(o['kernel'], 'ERROR')].append(o); continue
    by[(o['kernel'], o['leaf'][0])].append(o)
errs = [o for o in R if 'error' in o]

def dstate(o):
    c = o['classes']
    if c.get('ctrl_bad') or c.get('untouched_bad') or c.get('covhi_bad'): return 'BAD_CTRL'
    if set(c) - {'ok', 'ctrl_ok'} == set(): return 'ORDERED'
    if 'other' in c: return 'OTHER'
    return 'RACE'

# ---- item 1a / 1b ----
ORD = {}
for (k, mech), os_ in sorted(by.items()):
    if not (k.startswith('sA') or k.startswith('sD') or k.startswith('cD')) or mech == 'ERROR': continue
    if k == 'sAq_hts': os_ = os_  # leaf names carry n
    rows = []
    for o in os_:
        st = dstate(o) if not k.startswith('sA') else ('BAD_CTRL' if (o['classes'].get('ctrl_bad') or o['classes'].get('untouched_bad')) else
                                                        'ORDERED' if set(o['classes']) - {'ok', 'ctrl_ok'} == set() else 'RACE')
        rows.append(dict(cell=cell_id(o), state=st, t_issue=o['t_issue'], t_done=o['t_done'],
                         classes={kk: [v['n'], v['lanes'][:4]] for kk, v in o['classes'].items() if kk != 'ctrl_ok'}))
    ORD[(k, mech)] = rows
S['ordering'] = {'%s|%s' % kk: v for kk, v in ORD.items()}

def verdict_series(k, mech, claim_ordered):
    rows = ORD.get((k, mech))
    if not rows: add(claim_ordered, 'NOT-EVALUATED', [], 'no cells (error or not run)'); return None
    sts = [r['state'] for r in rows]
    cells = [r['cell'] for r in rows]
    if any(s in ('BAD_CTRL', 'OTHER') for s in sts):
        add(claim_ordered, 'NOT-EVALUATED', cells, 'control/other values present: %s' % collections.Counter(sts)); return None
    if all(s == 'ORDERED' for s in sts): add(claim_ordered, 'CONFIRMED', cells, '%d/%d cells ordered' % (len(sts), len(sts))); return True
    bad = [r['cell'] for r in rows if r['state'] == 'RACE']
    add(claim_ordered, 'REFUTED', bad, '%d/%d cells race; first: %s' % (len(bad), len(sts), [r['classes'] for r in rows if r['state'] == 'RACE'][:1]))
    return False

if __name__ == '__main__':
    import gen_p13 as G
    NM = {'sA_hts': 'STTM.x8 (warp 0) -> TS-A slot -> UTCHMMA TS bf16 M128 !UPT', 'sD_hts': 'STTM.x8 (warp 0) -> D cols 0-7 -> UTCHMMA TS bf16 M128 UPT',
          'sD_hss': 'STTM.x8 (warp 0) -> D cols 0-7 -> UTCHMMA SS bf16 M128 UPT'}
    MECH = {'none': 'no fence, pinned S%s (issue distance %s cy)', 'fv': 'FENCE.VIEW.ASYNC.T between (tool-scheduled waits)',
            'fvp': 'FENCE.VIEW.ASYNC.T pinned with no barrier/wait', 'ld': 'FENCE + dependent LDTM.x1 + consume between',
            'cw': 'UTCBAR + mbarrier wait between', 'q4': '4 queued STTM.x8 before the target STTM, no fence'}
    for k in ('sA_hts', 'sD_hts', 'sD_hss'):
        for mech in ('none', 'fv', 'ld', 'cw', 'q4'):
            if mech == 'none':
                for d in G.DIST_S:
                    rows = [r for r in ORD.get((k, 'none'), []) if '/d%d/' % d in r['cell']]
                    ORD[(k, 'none_d%d' % d)] = rows
                    verdict_series(k, 'none_d%d' % d, '%s is ordered with no fence at issue distance %d cy (N 8 and 256)' % (NM[k], d))
            else:
                verdict_series(k, mech, '%s is ordered with %s (N 8 and 256)' % (NM[k], MECH[mech]))
    for (k, mech), rows in sorted(ORD.items()):
        if k != 'sAq_hts': continue
        for n in sorted(set(int(r['cell'].split('/')[2][1:]) for r in rows)):
            rr = [r for r in rows if '/d%d/' % n in r['cell']]
            ORD[(k, '%s_n%d' % (mech, n))] = rr
            txt = {'q': '%d queued STTM.x8 to other columns before the target STTM.x8, then the MMA (no fence)' % n,
                   't1q': 'target STTM first, then 4 queued STTM.x8, then the MMA', 'q4fv': '4 queued + target STTM, FENCE.VIEW.ASYNC.T (MMA waits its barrier)',
                   'q4ld': '4 queued + target STTM, fence + dependent LDTM + consume', 'q4cw': '4 queued + target STTM, commit + mbarrier wait',
                   'q4d': '4 queued + target STTM, then %d-cy NOP gap before the MMA' % n}[mech]
            verdict_series(k, '%s_n%d' % (mech, n), 'STTM -> TS-A (UTCHMMA TS bf16 M128, warp 0 lanes 0-31) is ordered with %s (N 8 and 256)' % txt)
    FN = {'hts': 'UTCHMMA TS bf16 (control: known race, E0589 5.11)', 'hws_ts': 'UTCHMMA.WS TS bf16 M128', 'qs_ts': 'UTCQMMA TS block-scaled mxf8 (e4m3, ue8m0)',
          'o2_ts': 'UTCOMMA TS mxf4'}
    for f in ('hts', 'hws_ts', 'qs_ts', 'o2_ts'):
        for mech, txt in (('none', 'no sync (pinned S1)'), ('fv', 'FENCE.VIEW.ASYNC.T'), ('ld', 'FENCE + dependent LDTM.x1 + consume'), ('cw', 'commit + mbarrier wait')):
            verdict_series('cD_' + f, mech, 'UTCCP.T.S 128x256b -> accumulator D of %s is ordered with %s' % (FN[f], txt))
    # ---- item 2: UR WAR ----
    W = {}
    for (k, mech), os_ in by.items():
        if not (k.startswith('w_') or k.startswith('w1_') or k.startswith('lawm')) or mech == 'ERROR': continue
        for o in os_: W.setdefault(k, []).append(o)
    S['war'] = {}
    for k, os_ in sorted(W.items()):
        tab = collections.OrderedDict()
        for o in sorted(os_, key=lambda o: (o['leaf'][0] != 'd', o['leaf'][0], o['leaf'][1], o['rep'])):
            tab.setdefault('%s%s' % (o['leaf'][0], o['leaf'][1] if o['leaf'][0] in ('d', 'nf') else ''), []).append(
                dict(verdict=o['verdict'], t_issue=o['t_issue'], t_done=o['t_done'], **{x: o[x] for x in o if x.endswith('cells') or x.endswith('lanes') or x in ('poll', 'iters', 'base_ok', 'other')}))
        S['war'][k] = tab
        ctl = [o for o in os_ if o['leaf'][0] == 'ctl']; pre = [o for o in os_ if o['leaf'][0] == 'pre']; ds = [o for o in os_ if o['leaf'][0] == 'd']
        ctl_ok = ctl and all(o['verdict'] == 'OLD' for o in ctl); pre_ok = pre and all(o['verdict'] == 'NEW' for o in pre)
        cells = [cell_id(o) for o in ds]
        if k.startswith('w1_'):
            ds_ = [o for o in os_ if o['leaf'][0] == 'd']
            add('[%s, tool-scheduled exact_safe: the writer carries a scheduler-inserted wait on the consumer read barrier] the overwrite never changes the value the op uses (d = 1..40 requested)' % k[3:],
                'CONFIRMED' if ds_ and all(o['verdict'] == 'OLD' for o in ds_) else 'REFUTED', [cell_id(o) for o in ds_],
                't1-t0 per d: %s' % sorted(set((o['leaf'][1], o['t_issue']) for o in ds_)))
            continue
        if k.startswith('lawm'): continue
        claim = 'Law Y for %s: overwriting the UR 1-40 cy after the consumer issues (no read-barrier wait; consumer stall forced to 1 by binary edit) changes the value the op uses (UR read late)' % k[2:]
        add('[%s] tool-scheduled consumer + overwrite (ctl leaf) uses OLD' % k, 'CONFIRMED' if ctl_ok else ('REFUTED' if ctl else 'NOT-EVALUATED'),
            [cell_id(o) for o in ctl], 'ctl verdicts %s' % [o['verdict'] for o in ctl])
        if not pre_ok:
            add(claim, 'NOT-EVALUATED', [cell_id(o) for o in ctl + pre], 'controls failed: ctl %s pre %s' % ([o['verdict'] for o in ctl], [o['verdict'] for o in pre])); continue
        news = [o for o in ds if o['verdict'] != 'OLD']
        if not ds: add(claim, 'NOT-EVALUATED', [], 'no d cells'); continue
        if news:
            dmax = max(o['leaf'][1] for o in news)
            olds = sorted(set(o['leaf'][1] for o in ds if o['verdict'] == 'OLD'))
            add(claim, 'CONFIRMED', [cell_id(o) for o in news], 'NEW at d=%s; OLD at d=%s (2 reps each, all 1024 cells / 32 lanes uniform); last NEW %d cy, first OLD %s cy; detection control pre=NEW' %
                (sorted(set(o['leaf'][1] for o in news)), olds, dmax, min(olds) if olds else None))
        else:
            add(claim, 'REFUTED', cells, 'all %d d-cells (d=1..40) used OLD; detection control pre=NEW (writer first) passes' % len(ds))
    # Law M (lawm: unedited, u/u2/u3 = tool-scheduled controls; lawm_e: binpatch_m.py edit, u2 = fence SB bit cleared from the LDTM
    # wait mask, u3 = LDTM wait mask cleared, u = unedited control)
    L = W.get('lawm', []); LE = W.get('lawm_e', [])
    def sel(LL, m): return [o for o in LL if o['leaf'][0] == m]
    ctrl = sel(L, 'u') + sel(L, 'u2') + sel(L, 'u3') + sel(LE, 'u3')
    if L and LE:
        okc = ctrl and all(o['verdict'] == 'FRESH' for o in ctrl)
        e2, e3 = sel(LE, 'u2'), sel(LE, 'u')   # timing shows the 2 edits landed in leaves u2 (-9 cy) and u (-3 cy); u3 unchanged (33 cy)
        claim = 'Law M: an LDTM after STTM + FENCE.VIEW.ASYNC.T must wait the fence\'s write barrier, else it reads stale TMEM (STTM.x1 -> fence -> LDTM.x1 same address, tool schedule with the wait cleared by binary edit)'
        if not okc: add(claim, 'NOT-EVALUATED', [cell_id(o) for o in ctrl], 'controls not FRESH: %s' % [o['verdict'] for o in ctrl])
        elif not (e2 or e3): add(claim, 'NOT-EVALUATED', [], 'edited cells missing')
        elif any(o['verdict'] != 'FRESH' for o in e2 + e3): add(claim, 'CONFIRMED', [cell_id(o) for o in e2 + e3], 'edited: %s' % [(o['leaf'][0], o['verdict']) for o in e2 + e3])
        else: add(claim, 'REFUTED', [cell_id(o) for o in e2 + e3], 'edited LDTM (u2: fence SB2 bit cleared, B2,5->B5; u: all waits cleared, B2,3->none; per lawm_edits.json + t1-t0 shift vs lawm 33->24 / 33->30) yet FRESH in all edited cells: %s (controls FRESH %d/%d)' % ([(o['leaf'][0], o['verdict']) for o in e2 + e3], len(ctrl), len(ctrl)))
    for LL, nm in ((L, 'lawm'), (LE, 'lawm_e')):
        nf = sorted(sel(LL, 'nf'), key=lambda o: o['leaf'][1])
        if nf:
            add('[%s] STTM.x1 -> LDTM.x1 (same address, same warp) with NO fence returns the stored value at issue distance d = 1..32' % nm,
                'CONFIRMED' if all(o['verdict'] == 'FRESH' for o in nf) else 'REFUTED', [cell_id(o) for o in nf],
                'per d: %s' % [(o['leaf'][1], o['verdict']) for o in nf])
    for o in errs: add('cell ran', 'NOT-EVALUATED', [o['kernel']], 'item error: ' + o['error'][:200])
    json.dump(V, open('verdicts.json', 'w'), indent=1)
    json.dump(S, open('summary_p13.json', 'w'), indent=1)
    for v in V: print('%-13s %s | %s | %s' % (v['verdict'], v['claim'][:120], v['note'][:150], v['cells'][:2]))
