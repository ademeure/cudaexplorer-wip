"""build_rates.py <out.json> [root] : every cycles-per-op rate the E0591 sections publish, with the per-rung data it was fitted on,
in the format wiki/tools/experiment_ladder.py reads (rule 4a): {"records": [{id, cy, M: [ladder x], per_warp: [{elapsed: [...]}], unit, source}]}.
root = the dir holding the x_p<NN>_* package dirs (default: the first of cwd, this script's dir, its parent, its grandparent that has them).
Reads only x_p*/ files. A full file > 1 MB is not committed (sha256-listed); its .compact.json (< 3 MB) is, and is then named as source.
Conventions (as E0590 rates.json):
  1-CTA / 2-CTA MMA ladders: M = MMAs per rung (32/64/128/256), elapsed = CTA- (cluster-) median of the rep-median done time per rung.
  multi-issuer (mm2/mm3): M = MMAs per warp per rung, elapsed = max over issuing warps (p05: SM span) per rung; cy = slope / divisor (= nissue).
  two CTAs per SM (p05 two3): elapsed = SM window (earliest t0 .. latest t2 over both CTAs); cy = slope / 2; 4pt / 3pt (rungs 64-256) / 2pt (128-256).
  commit ladders (p06): M = k MMAs before one UTCBAR, elapsed = t0 -> barrier arrival (or MMA issue time for the issue rate, k <= 8).
  UTCCP + MMA (p14): alone ladders per stream; pair cost = rung-2 -> rung-3 increment of the shorter stream's concurrent done time
  (M = that stream's op count at rungs 2, 3); hand-off: M = A tiles (8/16/32), elapsed = done.
  TMEM (p16 core7): M = ops per rung (4, 8), elapsed = median ld4/ld8 (st4/st8) block time; cy = per-op slope.
Each record carries prov ([A:E0591 sm_100a@B200] / [A:E0591 sm_103a@B300]); the id prefix (p01..p16) maps to the E0591 section via
`sections`. rung_issue_med / nctas are left in the sources (size). Where the OLS slope of the stored median rungs / divisor differs from
the published cy by > 0.02 cy, `note` says so (none at build time). cy is rounded to 6 decimals (float noise such as 30.000000000000004).
x_p04_cg2/res_A.json (17.8 MB) is not committed. Its 65 records (slow-pair clusters, 1-CTA cells on slow-pair SMs, ctl_dev_footprint) are
read from the committed extract x_p04_cg2/res_A_slowctl.json when it exists (written by `build_rates.py --extract-resA <out> [root]`,
sha256 of res_A.json inside), else from res_A.json, else dropped (and listed as a missing input)."""
import json, os, sys, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXTRACT_TAGS = ('slow2_a', 'slow2_b', 'slow2_m256', 'slow1_a', 'slow1_b', 'slow1_m64', 'ctl_dev_footprint_M256', 'ctl_dev_footprint_M128')
if len(sys.argv) > 1 and sys.argv[1] == '--extract-resA':
    # python3 build_rates.py --extract-resA <out.json> [root]: the fields this script reads from x_p04_cg2/res_A.json, for the 8 cells above
    import hashlib
    sys.argv = sys.argv[1:]
    _root = sys.argv[2] if len(sys.argv) > 2 else os.getcwd()
    _p = os.path.join(_root, 'x_p04_cg2/res_A.json')
    _keep = ('kind', 'M', 'N', 'W', 'form', 'tag', 'cy', 'ladder_mma', 'rung_done_med', 'rung_issue_med', 'gpu_uuid')
    _out = dict(note='Extract of x_p04_cg2/res_A.json (not committed, 17.8 MB) for the cells E0591 rates.json reads: slow2_* per-cluster and '
                     'slow1_* per-CTA done-time rungs (rep-median), ctl_dev_footprint_* rung medians. Written by build_rates.py --extract-resA.',
                src='x_p04_cg2/res_A.json', src_sha256=hashlib.sha256(open(_p, 'rb').read()).hexdigest(), summ=[])
    for o in json.load(open(_p))['summ']:
        if o.get('tag') not in EXTRACT_TAGS: continue
        e = {k: o[k] for k in _keep if k in o}
        if 'per_cluster' in o and o['tag'].startswith('slow2'):
            e['per_cluster'] = [{k: c[k] for k in ('k', 'smid0', 'smid1', 'slope', 'done')} for c in o['per_cluster']]
        if 'per_cta' in o:
            e['per_cta'] = [{k: c[k] for k in ('smid', 'slope', 'done')} for c in o['per_cta']]
        _out['summ'].append(e)
    assert sorted(e['tag'] for e in _out['summ']) == sorted(EXTRACT_TAGS)
    with open(sys.argv[1], 'w') as fh: json.dump(_out, fh, separators=(',', ':'))
    print('wrote', sys.argv[1], os.path.getsize(sys.argv[1]), 'B'); sys.exit(0)
def find_root():
    if len(sys.argv) > 2: return sys.argv[2]
    for d in (os.getcwd(), HERE, os.path.dirname(HERE), os.path.dirname(os.path.dirname(HERE))):
        if os.path.isdir(os.path.join(d, 'x_p02_legality1cta')): return d
    sys.exit('no x_p*/ package dirs found; pass root as argv[2]')
ROOT = find_root()
B200, B300 = '[A:E0591 sm_100a@B200]', '[A:E0591 sm_103a@B300]'
MISSING = []   # (what, file) for inputs absent under ROOT

def load(rel):
    """-> (obj, source name as committed). Prefer the full file; fall back to its .compact.json."""
    full, comp = os.path.join(ROOT, rel), os.path.join(ROOT, rel[:-5] + '.compact.json')
    src = rel
    if os.path.exists(full):
        sz = os.path.getsize(full)
        if sz > 1_000_000:
            src = rel[:-5] + '.compact.json' if os.path.exists(comp) and os.path.getsize(comp) < 3_000_000 else rel + ' (not committed; sha256 in LARGE_ARTIFACTS.sha256)'
        return json.load(open(full)), src
    if os.path.exists(comp): return json.load(open(comp)), rel[:-5] + '.compact.json'
    MISSING.append(rel); return None, rel

SECTIONS = {'p01': 's1 (CORE 1, 7d)', 'p02': 's1 (CORE 2)', 'p03': 's2.1', 'p04': 's2.2-2.3', 'p05': 's3.1, s3.4', 'p06': 's3.5-3.7',
            'p12': 's6.5-6.6', 'p14': 's7.5', 'p15': 's8.1, s8.5', 'p16': 's8.2, s8.4, s8.7'}   # record id prefix -> E0591 README section
recs = []
def add(id_, cy, M, el, unit, src, prov, sec, **kw):
    if cy is None or M is None or el is None: return
    M = [float(x) if isinstance(x, float) and not float(x).is_integer() else int(x) for x in M]
    el = [int(x) if float(x).is_integer() else float(x) for x in el]
    assert len(M) == len(el) >= 2, id_
    cy = round(float(cy), 6)
    cy = int(cy) if cy.is_integer() else cy
    r = dict(id=id_, cy=cy, M=M, per_warp=[dict(elapsed=el)], unit=unit, source=src, prov=prov)   # sec: see SECTIONS (by package)
    r.update({k: v for k, v in kw.items() if v is not None and k not in ('issue_elapsed', 'nctas')})   # size: rung_issue_med / nctas stay in the source
    div = r.get('divisor', 1) or 1
    sl = float(np.polyfit(np.array(M, float), np.array(el, float), 1)[0]) / div
    if abs(sl - r['cy']) > 0.02:
        r['note'] = (r.get('note', '') + '; ' if r.get('note') else '') + \
            f'OLS slope of the stored rungs{" / %d" % div if div != 1 else ""} = {sl:.4f} (published cy {r["cy"]:.4f}, diff {sl - r["cy"]:+.4f}): published cy is the median of per-CTA (per-cluster) slopes'
    recs.append(r)

U1 = 'cy per MMA instruction per SM'
U2 = 'cy per 2-CTA MMA per SM pair'
UM = 'cy per MMA per SM; elapsed = max over issuing warps; cy = slope/divisor (nissue)'

# ---------------- section A (s1): p01, p02 ----------------
s, src = load('x_p01_footprint/summary_p01.json')
if s:
    for name, o in s['item1_gen_sample'].items():
        add(f'p01/item1_gen_sample:{name}', o['now']['cy'], o['ladder_mma'], o['rung_done_med'], U1, src, B200, 's1.1 stale-D re-check')
    for name, o in s['item7d'].items():
        form = {'mxf8': 'qs_ts', 'mxf4': 'o2_ts'}[o['kind']]
        add(f'p01/item7d:{form}:{o["kind"]}:M128:N{o["N"]}', o['cy'], o['ladder_mma'], o['rung_done_med'], U1, src, B200, 's1.9 CORE 7d',
            issue_elapsed=o.get('rung_issue_med'))
for b in ('b2', 'b3'):
    d, src = load(f'x_p02_legality1cta/res_{b}.json')
    if not d: continue
    for o in d['summ']:
        if not isinstance(o.get('rung_done_med'), list) or o.get('cy') is None: continue
        tag = f'p02/{b}/i{o["item"]}p{o["pos"]}:{o["form"]}:{o["kind"]}:M{o["M"]}:N{o["N"]}' + (':sparse' if o.get('sparse') else '')
        if o.get('meta_rel') not in (None, 256): tag += f':meta{o["meta_rel"]}'
        if o.get('sfa_rel') not in (None, 256): tag += f':sfa{o["sfa_rel"]}'
        if o.get('note'): tag += ':' + o['note']
        add(tag, o['cy'], o['ladder_mma'], o['rung_done_med'], U1, src, B200, 's1.2-1.5 CORE 2 (law scores over all ran cells)',
            issue_elapsed=o.get('rung_issue_med'), nctas=o.get('n_complete'))

# ---------------- section B (s2): p03, p04 ----------------
d, src = load('x_p03_ws/res_p03_ws.json')
if d:
    for o in d['controls']:
        if o['grp'] == 'gate_neg': continue          # its cy is not published (the cell is a value-gate control)
        f = o['form'] if o['grp'] == 'ctl' else f'mm2_{o["form"]}_{o.get("mod")}'
        add(f'p03/controls:{f}:{o["kind"]}:M{o["M"]}:N{o["N"]}', o['cy'], o['ladder_mma'], o['rung_done_med'], U1, src, B200,
            's2.1 controls item', issue_elapsed=o.get('rung_issue_med'), nctas=o.get('nctas'))
    for t in d['trap_cells']:
        c = t['inlaunch_ctl']
        add(f'p03/inlaunch_ctl/{t["file"].split("/")[-1][4:-5]}.item{t["item"]}:{t["form"]}:M{t["M"]}:N{c["N"]} (before untried N{t["N"]})',
            c['cy'], c['ladder_mma'], c['rung_done_med'], U1, src, B200, 's2.1 untried cells, in-launch N64 control',
            issue_elapsed=c.get('rung_issue_med'))
a, srca = load('x_p04_cg2/ana.json')
if a:
    for o in a['b']:
        add(f'p04/{o["batch"]}/{o["tag"]}:cg2:{"TS" if o["ts"] else "SS"}:{o["kind"]}:M{o["M"]}:N{o["N"]}', o['cy'], o['ladder'],
            o['rung_done_med'], U2, srca, B200, 's2.2 4b', issue_elapsed=o.get('rung_issue_med'))
    for o in a['c']:
        add(f'p04/{o["batch"]}/{"c_sp16" if o["batch"] == "B" else "c_sp"}:cg2:{"TS" if o["ts"] else "SS"}:sparse:{o["kind"]}:M{o["M"]}:N{o["N"]}',
            o['cy'], o['ladder'], o['rung_done_med'], U2, srca, B200, 's2.2 4a/4c', issue_elapsed=o.get('rung_issue_med'))
    for b in ('A', 'B'):
        sl = a['slow'][b]
        for cell, o in list(sl['cells2'].items()) + list(sl['cells1'].items()):
            two = cell.startswith('slow2')
            add(f'p04/{b}/{cell}:{"cg2b" if two else "mma"}_h_ts:bf16:M{ {"slow2_m256": 256, "slow1_m64": 64}.get(cell, 128)}:N16:board-median',
                o['cy'], o['ladder'], o['rung_done_med'], U2 if two else U1, srca, B200, 's2.3 6.1 slow pairs, board median')
    for b in ('A', 'B'):
        if b == 'A' and os.path.exists(os.path.join(ROOT, 'x_p04_cg2/res_A_slowctl.json')):
            # the committed extract of res_A.json carries every field read below; prefer it so `source` names a committed file
            r, srcr = json.load(open(os.path.join(ROOT, 'x_p04_cg2/res_A_slowctl.json'))), 'x_p04_cg2/res_A_slowctl.json'
        else:
            r, srcr = load(f'x_p04_cg2/res_{b}.json')
        if not r: continue
        cells = {o['tag']: o for o in r['summ'] if o.get('tag')}
        for cell in ('slow2_a', 'slow2_b', 'slow2_m256'):
            o = cells[cell]
            slow = {(p[0], p[1]) for p in a['slow'][b]['cells2'][cell]['slow_pairs']}
            for pc in o['per_cluster']:
                if (pc['smid0'], pc['smid1']) in slow:
                    add(f'p04/{b}/{cell}:cg2b_h_ts:bf16:M{o["M"]}:N16:cluster{pc["k"]}(SM{pc["smid0"]},{pc["smid1"]}) slow pair',
                        pc['slope'], o['ladder_mma'], pc['done'], U2 + ' (one cluster)', srcr, B200, 's2.3 6.1 slow pairs')
        slow_sms = {int(x) for x in a['slow'][b]['cells1']['slow1_a']['at_slow2_sms']}
        for cell in ('slow1_a', 'slow1_b', 'slow1_m64'):
            o = cells[cell]
            for pc in o['per_cta']:
                if pc['smid'] in slow_sms:
                    add(f'p04/{b}/{cell}:mma_h_ts:bf16:M{o["M"]}:N16:SM{pc["smid"]} (slow-pair SM)', pc['slope'], o['ladder_mma'], pc['done'],
                        U1 + ' (one CTA)', srcr, B200, 's2.3 6.1 1-CTA comparator on slow-pair SMs')
        if b == 'B':
            for o in r['summ']:
                if o.get('tag') == 'a_leg_sp1' and o.get('cy') is not None:
                    add(f'p04/B/a_leg_sp1:mma_i_ss:sparse:s8:M{o["M"]}:N{o["N"]}', o['cy'], o['ladder_mma'], o['rung_done_med'], U1, srcr, B200,
                        's2.2 4a', issue_elapsed=o.get('rung_issue_med'))
        if b == 'A':
            for o in r['summ']:
                if o.get('tag') in ('ctl_dev_footprint_M256', 'ctl_dev_footprint_M128'):
                    add(f'p04/A/{o["tag"]}:cg2b_h_ss:bf16:M{o["M"]}:idesc N{ {256: 80, 128: 96}[o["M"]]} (gate W{o["W"]})', o['cy'],
                        o['ladder_mma'], o['rung_done_med'], U2, srcr, B200, 's2.3 6.2 device footprint control (rate follows idesc N)',
                        issue_elapsed=o.get('rung_issue_med'))

# ---------------- section C (s3): p05, p06 ----------------
d, src = load('x_p05_issuers/res_p05.json')
PW = {('h_ss', 128, 128, 4), ('hws_ss', 128, 128, 4), ('h_ts', 128, 128, 3)}   # per-warp values printed in s3.1
if d:
    for it in d['items']:
        for st in it['steps']:
            for i, c in enumerate(st.get('cells') or []):
                if c.get('cy_per_mma_SM_rungmed') is None: continue
                ni = c['nissue']
                id_ = f'p05/{it["item"]}/{st["func"]}#{i}:{c["form"]}:{c["kind"]}:{c["mod"]}:M{c["M"]}:N{c["N"]}:ni{ni}:{c["tag"]}'
                add(id_, c['cy_per_mma_SM_rungmed'], c['ladder_mma_per_warp'], c['rung_SM_span_med'],
                    UM.replace('max over issuing warps', 'SM span (first t0 .. last t2) of the issuing warps'), src, B200,
                    's3.1 CORE 5a', nissue=ni, divisor=ni)   # per-warp arrays: res_p05.json rung_done_med_per_warp
                if (c['form'], c['M'], c['N'], ni) in PW and c['tag'] in ('512col', 'ws', 'ni3_N128'):
                    add(id_ + ':per-warp(warp0)', c['cy_per_mma_warp'], c['ladder_mma_per_warp'], c['rung_done_med_per_warp'][0],
                        'cy per MMA per issuing warp (warp 0, never desynced)', src, B200, 's3.1 CORE 5a per-warp')
d, src = load('x_p05_issuers/res_s3_two_rederive.json')    # the s3.4 table's SM-window values (= res_p05_two.json rung_SM_span_med)
if d:
    for c in d['cells']:
        if c.get('want') != 2: continue          # the 11 one-CTA baselines publish no rate (s3.4 compares to the 1-CTA law)
        base = f'p05/two/{c["func"]}:{c["form"]}:M{c["M"]}:N{c["N"]}:2CTA/SM:SM-window'
        lad, sp = [32, 64, 128, 256], c['SM_window_rung_med']
        u = 'cy per MMA per SM; 2 CTAs/SM, M per CTA; elapsed = SM window; cy = slope/2'
        add(base + ':4pt', c['SMcy_4pt'], lad, sp, u, src, B200, 's3.4', divisor=2)
        add(base + ':3pt', c['SMcy_3pt'], lad[1:], sp[1:], u, src, B200, 's3.4', divisor=2)
        add(base + ':2pt', c['SMcy_2pt'], lad[2:], sp[2:], u, src, B200, 's3.4', divisor=2)
d, src = load('x_p06_commit/result_p06.json')
if d:
    for name, c in d['core1'].items():
        ks = sorted(int(k) for k in c['rungs'])
        add(f'p06/core1:cm_{c["form"]}:{c["kind"]}:M{c["M"]}:N{c["N"]}:commit-arrival', c['mma_cy_readme'], ks,
            [c['rungs'][str(k)]['t0_to_arrive'] for k in ks], 'cy per MMA (M = k MMAs before 1 UTCBAR; elapsed = t0 -> arrival)',
            src, B200, 's3.5 CORE 1 arrival law')
        k8 = [k for k in ks if k <= 8]
        iss = [c['rungs'][str(k)]['mma_issue'] for k in k8]
        add(f'p06/core1:cm_{c["form"]}:{c["kind"]}:M{c["M"]}:N{c["N"]}:mma-issue', float(np.polyfit(k8, iss, 1)[0]), k8, iss,
            'cy per MMA issue (M = k <= 8; elapsed = t0 -> t1)', src, B200, 's3.5 loop issue')
    for name, n in (('M256N64_mask3_mc', 64), ('M256N256_mask3_mc', 256)):
        c = d['core2'][name]
        ks = sorted(int(k) for k in c['rungs'] if int(k) >= 1)
        el = [c['rungs'][str(k)]['t0_to_own_arrival'] for k in ks]
        add(f'p06/core2:c2_cm:bf16:M256:N{n}:UTCBAR.2CTA.MULTICAST:own-arrival', {64: 43, 256: 128}[n], ks, el,
            'cy per 2-CTA MMA (M = k; elapsed = t0 -> issuer own-barrier arrival)', src, B200, 's3.6 issuer own-barrier law',
            note=f'cy is the E0590 s3.9 2-CTA rate that s3.6 confirms within 1 cy (as x_p06_commit/mk_results.py); '
                 f'OLS slope of these rungs = {np.polyfit(ks, el, 1)[0]:.4f}')
    a_ = d['core4']['a_stream']
    us = sorted(int(k) for k in a_['issue_cy'])
    add('p06/core4:cbt2:UTCBAR-stream:unrolled', a_['slope_cy_per_utcbar'], us, [a_['issue_cy'][str(u)] for u in us],
        'cy per UTCBAR issue (M = unrolled UTCBARs, no loop tail)', src, B200, 's3.7(a)')

# ---------------- section F (s6): p12 ----------------
d, src = load('x_p12_collB/result2.json')
def dec(h):
    x = int(h, 16); return ((x >> 24) & 0x1f) * 16, ((x >> 17) & 0x3f) * 8
if d:
    for it in d['items']:
        if it['item'] not in ('T_patterns', 'C_akeep_mxf8', 'C_akeep_mxf4', 'C_akeep_nvf4', 'C_controls'): continue
        for si, st in enumerate(it['steps']):
            for c in st.get('cells') or []:
                if c.get('cy') is None: continue
                M, N = dec(c['idesc'])
                add(f'p12/{it["item"]}/step{si}:{st["tag"]}:{st["cubin"]}:{st["func"]}:M{M}:N{N}', c['cy'], c['ladder_mma'], c['rung_done_med'],
                    U1, src, B200, 's6.5 CORE 5' if it['item'] == 'T_patterns' else 's6.6 CORE 6', issue_elapsed=c.get('rung_issue_med'))

# ---------------- section G (s7): p14 ----------------
d, src = load('x_p14_cp_mma_maps/res_p14.json')
if d:
    for s_ in d['streams']:
        k, N, r = s_['kernel'].split(':')[1], s_['N'], s_['rungs']
        add(f'p14/streams:{k}:N{N}:mma-alone', s_['mma_cy_alone'], [x['n_mma'] for x in r], [x['mma_alone'] for x in r], U1 + ' (32 CTAs; stream alone)',
            src, B200, 's7.5 each stream alone')
        add(f'p14/streams:{k}:N{N}:utccp-alone', s_['cp_cy_alone'], [x['n_cp'] for x in r], [x['cp_alone'] for x in r],
            'cy per UTCCP copy (32 CTAs; stream alone)', src, B200, 's7.5 each stream alone')
        st = 'cp' if r[2]['n_cp'] < r[2]['n_mma'] else 'mma'          # shorter stream (fewer ops at rung 3); tie -> mma
        xs, ys = [r[1][f'n_{st}'], r[2][f'n_{st}']], [r[1][f'{st}_conc'], r[2][f'{st}_conc']]
        add(f'p14/streams:{k}:N{N}:pair-cost', (ys[1] - ys[0]) / (xs[1] - xs[0]), xs, ys,
            f'cy per (MMA + UTCCP) pair (M, elapsed = {st} stream, rungs 2-3, concurrent)', src, B200,
            's7.5 two warps, pair cost', all_rungs=dict(M=[x[f'n_{st}'] for x in r], elapsed=[x[f'{st}_conc'] for x in r]))
    for h in d['handoff']:
        for var in ('h0', 'hm', 'hc', 'h1', 'h2'):
            o = h[var]
            add(f'p14/handoff:{h["kernel"].split(":")[1]}:N{h["N"]}:{var}', o['cy_per_step'], o['steps'], o['done'],
                'cy per A tile (UTCCP 128x256b and/or TS MMA per tile)', src, B200, 's7.5 A-tile hand-off',
                issue_elapsed=o.get('issue'))

# ---------------- section H (s8): p15, p16 ----------------
for fn, sec in (('res_c1_cg2.json', 's8.1 CORE 1'), ('res_c1_k64ref.json', 's8.1 CORE 1 K=64 reference')):
    d, src = load('x_p15_b300_corr/' + fn)
    if not d: continue
    for o in d['cells']:
        if o.get('cy') is None or not isinstance(o.get('rung_done_med'), list): continue
        K = 96 if o.get('k96') else 64
        add(f'p15/{fn[4:-5]}:{o["form"]}:{o["kind"]}:K{K}:M{o["M"]}:N{o["N"]}:W{o["W"]}', o['cy'], o['ladder_mma'], o['rung_done_med'], U2,
            src, B300, sec, issue_elapsed=o.get('rung_issue_med'))
d, src = load('x_p15_b300_corr/res_c5.json')
if d:
    for c in d['cells']:
        for o in c.get('summ') or []:
            if o.get('cy') is not None:
                add(f'p15/c5:{c["name"]}:{c["func"]}:idesc{o["idesc"]}', o['cy'], o['ladder_mma'], o['rung_done_med'], U1, src, B300,
                    's8.5 CORE 5 unedited control', issue_elapsed=o.get('rung_issue_med'), nctas=o.get('nctas'))
for fn, prov, items in (('res_p16_B300_b1.json', B300, ('dense', 'sparse_ss', 'sparse_ts', 'smalln', 'sparse_ws')),
                        ('res_p16_B200_b1.json', B200, ('dense', 'sparse_ss', 'sparse_ts'))):
    d, src = load('x_p16_b300_perf/' + fn)
    if not d: continue
    gpu = d['gpu']
    for item in items:
        for o in d['items'][item]['cells']:
            if o.get('cy') is None or not isinstance(o.get('rung_done_med'), list): continue
            sp = ':sparse' if item.startswith('sparse') else ''
            if o.get('tag'):
                add(f'p16/{gpu}/dense:core4_sbo:{o["tag"]}:{o["form"]}:{o["kind"]}:K{96 if o.get("k96") else 64}:M{o["M"]}:N{o["N"]}', o['cy'], o['ladder_mma'],
                    o['rung_done_med'], U1, src, prov, 's8.4(1) non-aliased layout', issue_elapsed=o.get('rung_issue_med'), nctas=o.get('nctas'))
            else:
                add(f'p16/{gpu}/{item}:{o["form"]}:{o["kind"]}:M{o["M"]}:N{o["N"]}{sp}', o['cy'], o['ladder_mma'], o['rung_done_med'], U1, src,
                    prov, 's8.2 CORE 2' + (' same-day B200 control' if gpu == 'B200' else ''), issue_elapsed=o.get('rung_issue_med'),
                    nctas=o.get('nctas'))
    if gpu == 'B300':
        for item in ('mm2_main', 'mm2_smalln'):
            for o in d['items'][item]['cells']:
                if o.get('cy_per_mma_SM') is None: continue
                ni = o['nissue']
                add(f'p16/B300/{item}:{o["func"]}:{o["kind"]}:K{96 if o["k96"] else 64}:M{o["M"]}:N{o["N"]}:ni{ni}', o['cy_per_mma_SM'],
                    o['ladder_mma'], o['rung_ymax_med'], UM, src, B300, 's8.4(2) A_KEEP floor / plain / multi-issuer', nissue=ni, divisor=ni)
for fn, prov in (('res_p16_B300_b1.json', B300), ('res_p16_B300_b2.json', B300), ('res_p16_B200_b1.json', B200)):
    d, src = load('x_p16_b300_perf/' + fn)
    if not d: continue
    uu = d['items']['tm']['uuid'][:8]
    for o in d['items']['tm']['cells']:
        lab = f'p16/{d["gpu"]}.{uu}/tm:32x32b:x{o["num"]}:nw{o["nw"]}:r{o["rep"]}'
        add(lab + ':LD', o['ld_cy_per_op'], [4, 8], [o['ld4'], o['ld8']], 'cy per LDTM per warp (nw warps concurrent)', src, prov, 's8.7 CORE 7')
        add(lab + ':ST', o['st_cy_per_op'], [4, 8], [o['st4'], o['st8']], 'cy per STTM per warp (nw warps concurrent)', src, prov, 's8.7 CORE 7')

ids = [r['id'] for r in recs]
assert len(ids) == len(set(ids)), 'duplicate ids'
with open(sys.argv[1], 'w') as fh:     # one record per line: valid JSON, greppable, ~half the size of indent=0
    fh.write('{"experiment": "E0591",\n"note": ' + json.dumps(__doc__) + ',\n"sections": ' + json.dumps(SECTIONS) + ',\n"records": [\n')
    fh.write(',\n'.join(json.dumps(r, separators=(',', ':')) for r in recs))
    fh.write('\n]}\n')
print(len(recs), 'records ->', sys.argv[1], '| root', ROOT, '| missing inputs:', MISSING or 'none')
