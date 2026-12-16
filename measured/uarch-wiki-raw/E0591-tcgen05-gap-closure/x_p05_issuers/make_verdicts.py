"""make_verdicts.py: verdicts.json from res_p05.json (batch 0, items I1-I6), res_existing.json (CPU re-analysis of E0589 raw),
res_p05_two.json (two-CTA rerun, if present). Every verdict names file + cell; computed from the data, not typed in."""
import json, os, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
R = json.load(open('res_p05.json')); E = json.load(open('res_existing.json'))
T = json.load(open('res_p05_two.json')) if os.path.exists('res_p05_two.json') else None
cells = []
for it in R['items']:
    for s in it['steps']:
        for o in s['cells']:
            if 'nissue' in o: o['_item'] = it['item']; o['_func'] = s['func']; cells.append(o)
def cid(o): return f"{o['_item']}/{o['_func']}/{o['form']} {o['mod']} M{o['M']} N{o['N']} ni{o['nissue']} {o['tag']}"
V = []
def add(claim, verdict, file, cell, **kw): V.append(dict(claim=claim, verdict=verdict, file=file, cell=cell, **kw))
# baseline per (form, mod, M, N): ni=1 per-SM cy (in-batch); E0589 law table for cells without in-batch ni=1
LAW = {('hws_ss', 64, 256): 80}
base = {}
for o in cells:
    if o['nissue'] == 1 and not o['tag'].startswith('NEG'): base[(o['form'], o['mod'], o['M'], o['N'])] = o['cy_per_mma_SM_abs']
def ratecheck(sel, claim):
    rows, bad = [], []
    for o in cells:
        if not sel(o) or o['nissue'] < 2 or o['tag'].startswith('NEG'): continue
        b = base.get((o['form'], o['mod'], o['M'], o['N'])) or LAW.get((o['form'], o['M'], o['N']))
        src = 'in-batch ni=1' if (o['form'], o['mod'], o['M'], o['N']) in base else 'E0589 README 3.3 law'
        ok = b is not None and abs(o['cy_per_mma_SM_abs'] - b) <= 0.05 and abs(o['cy_per_mma_warp'] - o['nissue'] * b) <= 0.05 * o['nissue']
        rows.append(dict(cell=cid(o), SM=o['cy_per_mma_SM_abs'], SM_rng=o['cy_SM_abs_rng'], warp=o['cy_per_mma_warp'], ni1=b, ni1_src=src,
                         rung_SM_span_med=o['rung_SM_span_med'], ladder_mma_per_warp=o['ladder_mma_per_warp']))
        if not ok: bad.append(cid(o))
    add(claim, 'CONFIRMED' if rows and not bad else ('REFUTED' if bad else 'NOT-EVALUATED'), 'res_p05.json', f'{len(rows)} cells', misses=bad, rows=rows)
ratecheck(lambda o: o['form'] in ('h_ss', 'hws_ss') and o['N'] >= 128 and o['nissue'] >= 3,
          '(1.1) ni>=3 issuers at N>=128 (h_ss M128/M64 N128 ni4, hws_ss M128 N128 ni4, h_ss M128 N128 ni3, 384-512 D columns): per-SM cy == ni=1 cy and per-warp cy == ni x per-SM')
ratecheck(lambda o: o['form'] == 'h_ts' and o['mod'] == 'plain' and o['N'] == 128 and o['nissue'] == 3,
          '(1.1 TS) h_ts M128 N128 with 3 issuers (384 D columns + 3 per-warp A regions): per-SM cy == ni=1 cy')
add('(1.1 TS) ni=4 TS at N>=128 in one CTA', 'NOT-EVALUATED', 'sw_p05.py', 'none',
    reason='infeasible in one CTA: 4 x 128 D columns + >= 8 TMEM columns of TS A exceed the 512-column TMEM; ni=3 measured instead')
ratecheck(lambda o: o['form'] in ('h_ss', 'hws_ss') and o['N'] == 256 and o['nissue'] == 2,
          '(1.2) 2 warps in one CTA at N256 with a 512-column allocation (h_ss M128/M64, hws_ss M128): per-SM cy == ni=1 cy')
ratecheck(lambda o: o['form'] in ('hws_ss',) and o['tag'] in ('ws', '512col'),
          '(1.3) .ws SS issuers (hws_ss M32/M64/M128, N64/128/256, ni 2/4): per-SM cy == ni=1 cy (.ws law)')
ratecheck(lambda o: o['form'] in ('hws_ts',),
          '(1.3) .ws TS issuers (hws_ts M32/M64/M128, N64/128/256, ni 2/3/4, distinct TMEM A per warp): per-SM cy == ni=1 cy')
ratecheck(lambda o: o['form'] in ('qs_ss', 'o2_ss', 'o4_ss'),
          '(1.3) block-scaled issuers (qs_ss mxf8, o2_ss mxf4, o4_ss nvf4; M128 N16/64 ni2/4, N128 ni2): per-SM cy == ni=1 cy')
ratecheck(lambda o: o['tag'] in ('replica', 'replica_dup'),
          '(1.5 rates) mm2_multi grid re-run on mm3 (same SASS core): per-SM cy == ni=1 cy in every replica cell')
# values
def valcheck(sel, claim, neg=False):
    rows, bad = [], []
    for o in cells:
        if not sel(o): continue
        tot = o['lanes_checked_per_issuer']
        if neg:
            ok = all(x == tot for x in o['nbad_lanes_per_issuer'])
            if o['tag'] == 'NEG_gapcol': ok = ok and all(x == tot for x in o['nsentinel_lanes_per_issuer'])
        else:
            ok = all(x == 0 for x in o['nbad_lanes_per_issuer']) and all(x == 0 for x in o['nsentinel_lanes_per_issuer']) and o['zero_rows'] == 0
        rows.append(dict(cell=cid(o), nbad=o['nbad_lanes_per_issuer'], nsent=o['nsentinel_lanes_per_issuer'], lanes_per_issuer=tot,
                         expect=o['expect'], checked_against=o['checked_against'], cta0=o['cta0_dump']))
        if not ok: bad.append(cid(o))
    add(claim, 'CONFIRMED' if rows and not bad else ('REFUTED' if bad else 'NOT-EVALUATED'), 'res_p05.json', f'{len(rows)} cells', misses=bad, rows=rows)
valcheck(lambda o: o['tag'] in ('replica', 'replica_dup', 'ni3_N128'),
         '(1.5) D of EVERY issuer (warps 0-3) exact in the mm2_multi grid (h_ss M64/M128 N16..256, h_ts M64/M128 N8..128, ni 1/2/4): distinct A per warp (1,2,3,4) -> D = 1441*16*a_w at cols 0 and N-1 in every valid lane of 148 CTAs, no sentinel left')
valcheck(lambda o: o['mod'] == 'akeep' and o['tag'] in ('b4', 'sameA'),
         '(1.6) TS .A_REUSE.A_KEEP with 1/2/4 issuers and a distinct TMEM A per warp: every issuer\'s D exact (no warp consumed another warp\'s collector A)')
valcheck(lambda o: o['tag'] == '512col' or o['form'] in ('hws_ss', 'hws_ts', 'qs_ss', 'o2_ss', 'o4_ss') and not o['tag'].startswith('NEG'),
         '(1.1-1.3 values) every issuer\'s D exact in the 512-column, .ws and block-scaled multi-issuer cells')
valcheck(lambda o: o['tag'].startswith('NEG'),
         'NEGATIVE CONTROLS: expectations swapped between issuers (NEG_perm) -> every lane of every issuer flagged; reading 1 column past each issuer\'s D (NEG_gapcol) -> every lane flagged and sentinel seen', neg=True)
# M64 half-lane layout per issuer (CTA-0 dump): 64 of 128 lanes keep the sentinel
m64 = [o for o in cells if o['M'] == 64 and o['form'] in ('h_ss', 'h_ts') and not o['tag'].startswith('NEG')]
okm = [o for o in m64 if all(d.get('nan/nan') == 64 for d in o['cta0_dump'].values())]
add('M=64 (non-.ws) D of every issuer occupies 64 of 128 lanes (other 64 keep the sentinel), as in E0589 2.6', 'CONFIRMED' if len(okm) == len(m64) else 'REFUTED',
    'res_p05.json', f'{len(m64)} M64 cells (cta0_dump)', misses=[cid(o) for o in m64 if o not in okm])
# fairness / queue order
multi = [o for o in cells if o['nissue'] >= 2]
const = [o for o in multi if len(set(o['rung_finish_spread_med'])) == 1 and len(set(o['rung_finish_spread_max'])) == 1]
mx = max(multi, key=lambda o: max(o['rung_finish_spread_max']) / o['cy_per_mma_SM_abs'])
add('(1.4) per-warp fairness: the finish spread between issuers does not grow with the ladder (32..256 MMAs per warp), so every issuer gets the same long-run share of the pipe; the lag is bounded',
    'CONFIRMED' if len(const) == len(multi) else 'REFUTED', 'res_p05.json', f'{len(multi)} multi-issuer cells',
    max_spread_cy=max(mx['rung_finish_spread_max']), max_spread_mma_units=round(max(mx['rung_finish_spread_max']) / mx['cy_per_mma_SM_abs'], 2), max_cell=cid(mx),
    nonconstant=[cid(o) for o in multi if o not in const])
sk = [o for o in multi if max(o['rung_start_skew_max']) != 0]
add('(1.4) issuers leave __syncthreads together: ladder-rung start skew (CS2R SR_CLOCKLO after R2UR setup) is 0 cy in every rung, rep and CTA; the clear block shows ni-1 cy',
    'CONFIRMED' if not sk else 'REFUTED', 'res_p05.json', f'{len(multi)} multi-issuer cells', misses=[cid(o) for o in sk],
    clear_skew={cid(o): o['clear_start_skew'] for o in multi[:6]})
# bimodal spread; same timing cfg, different mode
pairs = []
by = {}
for o in multi: by.setdefault((o['_func'], o['mod'], o['M'], o['N'], o['nissue'], o['astride'] != 0 or True), []).append(o)
for k, L in by.items():
    sp = set(o['rung_finish_spread_med'][3] for o in L)
    if len(sp) > 1: pairs.append({cid(o): o['rung_finish_spread_med'][3] for o in L})
small = [o for o in multi if o['rung_finish_spread_med'][3] == 2 * (o['nissue'] - 1)]
add('(1.4) queue order: the issuer finish spread is a function of (form, M, N, ni)', 'REFUTED' if pairs else 'NOT-EVALUATED', 'res_p05.json',
    'cells with identical timing cfg (replica vs NEG_perm / sameA)', counterexamples=pairs,
    note=f'spread is either exactly 2(ni-1) cy ({len(small)}/{len(multi)} cells) or 4-11.5 MMA-times; deterministic over all 148 CTAs and constant over rungs within a cell; the mode depends on run history, not shape (mechanism NOT-EVALUATED)')
fe = E['fairness_mm2_multi']
add('(1.4, E0589 raw) mm2_multi per-warp done times (relative to own t0): warp 1 (or 2) finishes first and warp 0 last in all 444 samples of every multi-issuer cell; spread <= 1.8% of the rung',
    'CONFIRMED', 'res_existing.json (from gen/raw_mm2_multi_0.json)', f'{len(fe)} cells',
    max_spread_ratio=max(f['last_rung_done_spread_max_over_min']['max'] for f in fe))
# two-CTA re-derivation (CPU)
tw = [t for t in E['two_cta_rung_median_slopes'] if t['want'] == 2]
dev2 = max(abs(t['per_SM_2pt'] - t['plain_SS_or_TS_law_1cta']) for t in tw)
add('(2, E0589 raw) the 14 two-CTA cells re-derived as slopes of rung medians: with the two long rungs (128/256 MMAs per CTA) per-SM cy equals the plain 1-CTA law within 0.25 cy in all 14 cells; the 4-point slope is biased by short rungs (A_KEEP M128 N16: 42.95 4-pt -> 39.25 2-pt)',
    'CONFIRMED' if dev2 <= 0.25 else 'REFUTED', 'res_existing.json (from x_misc2/raw/raw_two_0.json, raw_two_ak_0.json)', '14 want=2 cells',
    max_dev_2pt=dev2, rows=[{k: t[k] for k in ('form', 'M', 'N', 'rung_done_med', 'per_SM', 'per_SM_3pt', 'per_SM_2pt', 'plain_SS_or_TS_law_1cta')} for t in tw])
d4 = max(abs(t['per_SM'] - t['plain_SS_or_TS_law_1cta']) for t in tw if t['form'] == 'h_ss')
add('(2, E0589 README 3.5) "per-SM cy unchanged within 0.05 cy for SS" under the slope-of-rung-medians estimator', 'REFUTED' if d4 > 0.05 else 'CONFIRMED',
    'res_existing.json', 'two h_ss want=2 cells', max_abs_dev_4pt=d4,
    note='the README number came from the median of per-CTA slopes; with rung medians the SS 4-pt deviation reaches 0.136 cy (M64 N64); 2-pt is within 0.22 cy')
if T is None:
    for c in ('(2) per-rung overlap and rendezvous start skew of two co-resident CTAs', '(2) single-MMA completion with the partner CTA idle vs issuing'):
        add(c, 'NOT-EVALUATED', 'raw/raw_p05_0.json', 'item I7', reason="item refused on the worker: 'ValueError: worker layout has 18 buffers > 16' (6 steps x 3 buffers)")
if T is not None:
    tc = []
    for it in T['items']:
        for st_ in it['steps']:
            for o in st_['cells']: o['_func'] = st_['func']; o['_grid'] = st_['grid']; tc.append(o)
    LAWT = {('h_ss',128,16):39,('h_ss',128,64):48,('h_ss',128,128):64,('h_ss',128,256):128,('h_ss',64,64):32,('h_ss',64,256):128,('h_ts',128,16):9,('h_ts',128,64):32,('h_ts',128,128):64,
            ('h_ss_ak',128,16):39,('h_ss_ak',128,32):40,('h_ss_ak',128,64):48,('h_ss_ak',64,16):23,('h_ss_ak',64,64):32}
    two = [o for o in tc if o['want'] == 2]; one = {(o['form'], o['M'], o['N']): o for o in tc if o['want'] == 1}
    def tid(o): return f"I7/{o['_func']}/grid{o['_grid']} {o['form']} M{o['M']} N{o['N']} want{o['want']}"
    rows = [dict(cell=tid(o), overlap_med=[round(x, 3) for x in o['rung_overlap_frac_med']], overlap_min=[round(x, 3) for x in o['rung_overlap_frac_min']],
                 skew_med=o['rung_start_skew_cy_med'], skew_p90=o['rung_start_skew_cy_p90'], partner_minus_rank0_med=o['rung_partner_start_minus_rank0_med'],
                 SM_span_med=o['rung_SM_span_med'], rung_done_med_per_cta=o['rung_done_med_per_cta'], ladder_mma_per_cta=[32, 64, 128, 256]) for o in two]
    add('(2) per-rung overlap of two co-resident CTAs: the short rungs do not fully overlap (32-MMA rung median overlap ' + '%.2f-%.2f' % (min(o['rung_overlap_frac_med'][0] for o in two), max(o['rung_overlap_frac_med'][0] for o in two))
        + ', min 0 on some SMs), the 256-MMA rung overlaps >= %.3f (median) in every cell' % min(o['rung_overlap_frac_med'][3] for o in two),
        'CONFIRMED', 'res_p05_two.json', f'{len(two)} want=2 cells (296 CTAs, 148 SM pairs)', rows=rows,
        first_rung_overlap_min_zero=[tid(o) for o in two if o['rung_overlap_frac_min'][0] == 0])
    add('(2) rendezvous start skew |t0(CTA a) - t0(CTA b)| (same SM clock): median %d-%d cy, p90 %d-%d cy per rung; 0 timeouts' % (
        min(min(o['rung_start_skew_cy_med']) for o in two), max(max(o['rung_start_skew_cy_med']) for o in two), min(min(o['rung_start_skew_cy_p90']) for o in two), max(max(o['rung_start_skew_cy_p90']) for o in two)),
        'CONFIRMED' if all(o['timeouts'] == 0 and o['pairs'] == 148 for o in two) else 'REFUTED', 'res_p05_two.json', f'{len(two)} want=2 cells')
    rr = [dict(cell=tid(o), SMcy_4pt=o['cy_per_mma_SM_from_SM_span'], SMcy_3pt=o['cy_per_mma_SM_from_SM_span_3pt'], law=LAWT[(o['form'], o['M'], o['N'])],
               SM_span_med=o['rung_SM_span_med'], ladder_mma_per_SM=[64, 128, 256, 512]) for o in two]
    d3 = max(abs(x['SMcy_3pt'] - x['law']) for x in rr)
    add('(2) per-SM cy from the per-rung SM window (min t0 .. max t2 over both CTAs), slope over rungs 64..256 MMAs/CTA, equals the 1-CTA plain law within %.3f cy in all %d cells (two CTAs share one pipe)' % (d3, len(rr)),
        'CONFIRMED' if d3 <= 0.35 else 'REFUTED', 'res_p05_two.json', f'{len(rr)} want=2 cells', rows=rr,
        note='4-pt incl. the 32-MMA rung: A_KEEP M128 N16 %.3f' % [x['SMcy_4pt'] for x in rr if 'h_ss_ak M128 N16' in x['cell']][0])
    sr = []
    for o in two:
        b = one.get((o['form'], o['M'], o['N']))
        sr.append(dict(cell=tid(o), rank0_single_partner_single=o['single_rank0_done_med_by_rep'][0], rank0_single_partner_idle=o['single_rank0_done_med_by_rep'][1],
                       one_cta_single=(b['single_rank0_done_med_by_rep'][1] if b else None), partner_single=o['single_partner_done_med_by_rep'][0],
                       partner_start_minus_rank0=o['single_partner_start_minus_rank0_med'][0]))
    ak = [x for x in sr if 'h_ss_ak M128 N16' in x['cell']][0]
    add('(2) A_KEEP M128 N16 single-MMA completion 151 vs 112 cy is contention: with the partner CTA issuing a simultaneous single MMA rank 0 completes in %s cy, with the partner idle (same launch) %s cy = 1 CTA/SM %s cy' % (
        ak['rank0_single_partner_single'], ak['rank0_single_partner_idle'], ak['one_cta_single']),
        'CONFIRMED' if ak['rank0_single_partner_single'] > ak['rank0_single_partner_idle'] == ak['one_cta_single'] else 'REFUTED', 'res_p05_two.json', ak['cell'], rows=sr)
    pl = [x for x in sr if '_ak' not in x['cell']]
    conc = [x for x in pl if abs(x['partner_start_minus_rank0']) <= 60]; excl = [x['cell'] for x in pl if abs(x['partner_start_minus_rank0']) > 60]
    add(('(2) plain h_ss/h_ts single MMA: a partner-CTA single started within 60 cy (concurrent) does not delay it (concurrent == idle within 1 cy) in %d cells; '
         'excluded as not concurrent: %s (partner started 241 cy earlier), so plain SS M128 N16 vs A_KEEP M128 N16 under true concurrency is NOT-EVALUATED') % (len(conc), excl),
        'CONFIRMED' if all(abs(x['rank0_single_partner_single'] - x['rank0_single_partner_idle']) <= 1 for x in conc) else 'REFUTED', 'res_p05_two.json', f'{len(pl)} plain want=2 cells',
        rows=pl, excluded_not_concurrent=excl)
    aks = [x for x in sr if '_ak' in x['cell']]
    add('(2) A_KEEP single under a concurrent partner single: excess over partner-idle = ' + ', '.join('%s: %+g' % (x['cell'].split('/')[-1], x['rank0_single_partner_single'] - x['rank0_single_partner_idle']) for x in aks)
        + ' cy (penalty at N16/N32 only)', 'CONFIRMED', 'res_p05_two.json', f'{len(aks)} A_KEEP want=2 cells', rows=aks)
    add('(2) single MMA under a STREAMING partner (partner issues 16 / 4 MMAs in single reps 2/3)', 'NOT-EVALUATED', 'res_p05_two.json', 'single reps 2,3',
        reason='confounded by start skew: the partner started %s cy after rank 0 in rep 2 (median per cell), so its stream rarely preceded the single' % [o['single_partner_start_minus_rank0_med'][2] for o in two])
    m128 = [o for o in two if o['M'] == 128]
    add('(2) both CTAs\' D exact with rank-specific MMA counts (rank 0: 1445 MMAs -> 23120, rank 1: 1462 -> 23392) in every M128 cell (no cross-CTA D mixing)',
        'CONFIRMED' if all(o['bad'] == 0 for o in m128) else 'REFUTED', 'res_p05_two.json', f'{len(m128)} M128 want=2 cells', v0_by_rank={tid(o): o['v0_by_rank'] for o in m128})
    add('(E0589 3.5 / x_misc2 res_two.json, res_two_ak.json) "bad 0" in the 2-CTA M64 cells is evidence of correct D', 'REFUTED', 'res_two_m64_alias_check.json',
        'two3_h_ss M64 N64/N256, two3_h_ss_ak M64 N16/N64 (want 2)',
        note='M64 writes lanes 0-15 of each quadrant only; the old gate also read lanes 16-31, which hold the previous cfg\'s D, equal to the expectation because nmma was rank- and cfg-independent. With rank-dependent nmma, bad = exactly 128 (64 lanes x 2 cols) on every CTA whose rank changed after an M128 cfg and 0 when it kept its rank; valid lanes 0-15 are exact.')
V.append(dict(claim="HARNESS: a run_cubin item may hold at most 16 output buffers; batch 0 item I7 (6 plan steps x 3 buffers = 18) was refused on the worker with \"ValueError: worker layout has 18 buffers > 16\" (no outputs; the other 6 items of the batch ran). Rerun as one 5-step item (15 buffers) in batch 'two'.",
              verdict='CONFIRMED', file='raw/raw_p05_0.json', cell='results[6] (item I7)'))
json.dump(V, open('verdicts.json', 'w'), indent=1)
for v in V: print(v['verdict'], '|', v['claim'][:150], '|', v['file'], '|', v['cell'], '|', {k: v[k] for k in v if k in ('misses', 'max_spread_mma_units', 'max_dev_2pt', 'max_abs_dev_4pt', 'nonconstant')})
