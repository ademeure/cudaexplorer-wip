"""ana_p05.py: analyse raw/raw_p05_0.json (+ items_meta_p05.json) -> res_p05.json"""
import sys, json, os, statistics as st, struct
HERE = os.path.dirname(os.path.abspath(__file__))
SP = '<scratch>'
sys.path.insert(0, SP + '/mcp'); sys.path.insert(0, HERE)
from kbrun import fetch, u32s
from sweep import lsq
from collections import Counter
os.chdir(HERE)
RAW = sys.argv[1] if len(sys.argv) > 1 else 'raw/raw_p05_0.json'
raw = json.load(open(RAW)); M = json.load(open(sys.argv[2] if len(sys.argv) > 2 else 'items_meta_p05.json'))
def u2f(x): return struct.unpack('<f', struct.pack('<I', x))[0]
def d32(a, b): return (a - b) & 0xffffffff if ((a - b) & 0xffffffff) < 0x80000000 else -((b - a) & 0xffffffff)
LAD = [32, 64, 128, 256]
out = dict(src=RAW, gpu_s=raw.get('modal_wait_s'), items=[])
res_list = raw.get('results') or []
for im, res in zip(M['metas'], res_list):
    rec = dict(item=im['item'], ok=res.get('ok'), error=(str(res.get('error'))[:400] if not res.get('ok') else None),
               gpu=(res.get('gpu') or {}).get('uuid'), steps=[])
    outs = res.get('outputs') or []
    for sm in im['steps']:
        srec = dict(func=sm['func'], grid=sm['grid'], cells=[])
        if not res.get('ok') or len(outs) <= sm['out_idx'][2]:
            srec['error'] = 'NO_OUTPUT'; rec['steps'].append(srec); continue
        try:
            w = u32s(fetch(outs[sm['out_idx'][1]])); dmp = u32s(fetch(outs[sm['out_idx'][2]]))
        except Exception as e:
            srec['error'] = 'FETCH ' + str(e)[:200]; rec['steps'].append(srec); continue
        G = sm['grid']; n = len(sm['cells'])
        if sm['func'].startswith('mm3'):
            for c, (meta, row) in enumerate(zip(sm['cells'], sm['rows'])):
                ni = meta['nissue']; o = dict(meta)
                sm_slope_abs, sm_slope_rel, warp_sl, skews, spreads, order1st, orderlast, rung_span = [], [], [], [], [], [], [], [[] for _ in range(4)]
                rung_spread = [[] for _ in range(4)]; rung_skew = [[] for _ in range(4)]; clr_skew = []
                rung_done_w = [[[] for _ in range(4)] for _ in range(ni)]
                nbad = [0] * ni; nsen = [0] * ni; vals = Counter(); smids = Counter(); zero_rows = 0
                for b in range(G):
                    base = 512 * (b * n + c)
                    Rw = [w[base + 128 * k: base + 128 * k + 128] for k in range(4)]
                    if all(Rw[0][2 * (p * 4) + 1] == 0 for p in range(4)): zero_rows += 1; continue
                    smids[Rw[0][66]] += 1
                    span_med, ymax = [], []
                    for p in range(4):
                        spans, ym = [], []
                        for r in range(3):
                            t0s = [Rw[k][32 + 2 * (p * 4 + r)] for k in range(ni)]; t2s = [Rw[k][33 + 2 * (p * 4 + r)] for k in range(ni)]
                            ref = t0s[0]
                            t0r = [d32(x, ref) for x in t0s]; t2r = [d32(x, ref) for x in t2s]
                            spans.append(max(t2r) - min(t0r)); ym.append(max(Rw[k][2 * (p * 4 + r) + 1] for k in range(ni)))
                            rung_spread[p].append(max(t2r) - min(t2r)); rung_skew[p].append(max(t0r) - min(t0r))
                            if p == 3:
                                skews.append(max(t0r) - min(t0r)); spreads.append(max(t2r) - min(t2r))
                                order1st.append(t2r.index(min(t2r))); orderlast.append(t2r.index(max(t2r)))
                        span_med.append(st.median(spans)); ymax.append(st.median(ym)); rung_span[p].append(st.median(spans))
                        for k in range(ni): rung_done_w[k][p].append(st.median(Rw[k][2 * (p * 4 + r) + 1] for r in range(3)))
                    cl0 = [Rw[k][64] for k in range(ni)]; clr_skew.append(max(d32(x, cl0[0]) for x in cl0) - min(d32(x, cl0[0]) for x in cl0))
                    sm_slope_abs.append(lsq(LAD, span_med)[0] / ni); sm_slope_rel.append(lsq(LAD, ymax)[0] / ni)
                    for k in range(ni):
                        warp_sl.append(lsq(LAD, [st.median(Rw[k][2 * (p * 4 + r) + 1] for r in range(3)) for p in range(4)])[0])
                    for q in range(4):
                        for i in range(ni):
                            nbad[i] += Rw[q][88 + i]; nsen[i] += Rw[q][92 + i]
                            vals[(i, u2f(Rw[q][80 + 2 * i]), u2f(Rw[q][81 + 2 * i]))] += 1
                # CTA-0 full-lane dump
                d0 = {}
                for i in range(ni):
                    base = (c * 4 + i) * 256
                    lanes = [(u2f(dmp[base + 2 * l]), u2f(dmp[base + 2 * l + 1])) for l in range(128)]
                    d0[i] = dict(Counter('%g/%g' % x for x in lanes).most_common(4))
                rm = [st.median(x) for x in rung_span] if rung_span[0] else None
                o.update(checked_against=[u2f(x) for x in row[20:20 + ni]], ctas=G - zero_rows, zero_rows=zero_rows,
                         cy_per_mma_SM_abs=(st.median(sm_slope_abs) if sm_slope_abs else None),
                         cy_SM_abs_rng=((min(sm_slope_abs), max(sm_slope_abs)) if sm_slope_abs else None),
                         cy_per_mma_SM_rungmed=(lsq(LAD, rm)[0] / ni if rm else None),
                         cy_per_mma_SM_relmax=(st.median(sm_slope_rel) if sm_slope_rel else None),
                         cy_per_mma_warp=(st.median(warp_sl) if warp_sl else None), ladder_mma_per_warp=LAD,
                         rung_SM_span_med=rm,
                         rung_done_med_per_warp=[[st.median(x) if x else None for x in rung_done_w[k]] for k in range(ni)],
                         last_rung_start_skew=(dict(med=st.median(skews), max=max(skews)) if skews else None),
                         last_rung_finish_spread=(dict(med=st.median(spreads), max=max(spreads)) if spreads else None),
                         rung_finish_spread_med=[st.median(x) if x else None for x in rung_spread],
                         rung_finish_spread_max=[max(x) if x else None for x in rung_spread],
                         rung_start_skew_max=[max(x) if x else None for x in rung_skew],
                         clear_start_skew=(dict(med=st.median(clr_skew), max=max(clr_skew)) if clr_skew else None),
                         last_rung_first_finisher=dict(Counter(order1st)), last_rung_last_finisher=dict(Counter(orderlast)),
                         nbad_lanes_per_issuer=nbad, nsentinel_lanes_per_issuer=nsen, lanes_checked_per_issuer=(G - zero_rows) * 4 * meta['nl'],
                         lane0_values=sorted([[k[0], k[1], k[2], v] for k, v in vals.items()])[:12], cta0_dump=d0)
                srec['cells'].append(o)
        else:
            for c, (meta, row) in enumerate(zip(sm['cells'], sm['rows'])):
                o = dict(meta); per = []
                for b in range(G):
                    R = w[128 * (b * n + c): 128 * (b * n + c) + 128]
                    per.append(R)
                bysm = {}
                for R in per: bysm.setdefault(R[100], []).append(R)
                o['ctas_per_sm_hist'] = dict(Counter(len(v) for v in bysm.values()))
                o['timeouts'] = sum(R[101] for R in per); o['bad'] = sum(R[104] for R in per)
                o['nmma_by_rank'] = dict(Counter('%d:%d' % (R[82], R[103]) for R in per).most_common(4))
                o['v0_by_rank'] = dict(Counter('%d:%g' % (R[82], u2f(R[105])) for R in per).most_common(4))
                o['tbase_hist'] = dict(Counter(R[102] & 0xffff for R in per))
                # per-CTA slopes (old estimator) and slope of rung medians
                ys = [[st.median(R[2 * (p * 4 + r) + 1] for r in range(3)) for p in range(4)] for R in per]
                o['rung_done_med_per_cta'] = [st.median(y[p] for y in ys) for p in range(4)]
                o['cy_per_mma_cta_slope_of_rung_medians'] = lsq(LAD, o['rung_done_med_per_cta'])[0]
                o['cy_per_mma_cta_median_of_slopes'] = st.median(lsq(LAD, y)[0] for y in ys)
                sing = [[R[65 + 2 * r] for R in per if R[82] == 0] for r in range(4)]
                o['single_rank0_done_med_by_rep'] = [st.median(s) if s else None for s in sing]
                o['single_rank0_done_p10_p90'] = [(sorted(s)[len(s) // 10], sorted(s)[9 * len(s) // 10]) if s else None for s in sing]
                if meta['want'] == 2:
                    pairs = [v for v in bysm.values() if len(v) == 2]
                    ov = [[] for _ in range(4)]; skew = [[] for _ in range(4)]; smspan = [[] for _ in range(4)]; ovfull = 0; nrung = 0
                    lead = [[] for _ in range(4)]; s_ov = [[] for _ in range(4)]; s_part_first = [[] for _ in range(4)]
                    for a, bb in pairs:
                        if a[82] != 0: a, bb = bb, a          # a = rank 0
                        spans_p = [[] for _ in range(4)]
                        for p in range(4):
                            for r in range(3):
                                a0, a2 = a[32 + 2 * (p * 4 + r)], a[33 + 2 * (p * 4 + r)]
                                b0, b2 = d32(bb[32 + 2 * (p * 4 + r)], a0), d32(bb[33 + 2 * (p * 4 + r)], a0)
                                a2r = d32(a2, a0)
                                inter = max(0, min(a2r, b2) - max(0, b0)); uni = max(a2r, b2) - min(0, b0)
                                ov[p].append(inter / uni if uni else 0); skew[p].append(abs(b0)); lead[p].append(b0)
                                spans_p[p].append(uni); nrung += 1
                                if b0 <= 0 <= b2 or 0 <= b0 <= a2r: ovfull += 0
                            smspan[p].append(st.median(spans_p[p]))
                        for r in range(4):
                            if bb[72 + 2 * r] == 0 and bb[73 + 2 * r] == 0: s_part_first[r].append(None); continue
                            b0 = d32(bb[72 + 2 * r], a[72 + 2 * r]); s_part_first[r].append(b0)
                    o['pairs'] = len(pairs)
                    o['rung_overlap_frac_med'] = [st.median(x) for x in ov]
                    o['rung_overlap_frac_min'] = [min(x) for x in ov]
                    o['rung_start_skew_cy_med'] = [st.median(x) for x in skew]
                    o['rung_start_skew_cy_p90'] = [sorted(x)[9 * len(x) // 10] for x in skew]
                    o['rung_partner_start_minus_rank0_med'] = [st.median(x) for x in lead]
                    o['rung_SM_span_med'] = [st.median(x) for x in smspan]
                    o['cy_per_mma_SM_from_SM_span'] = lsq([2 * x for x in LAD], o['rung_SM_span_med'])[0]
                    o['cy_per_mma_SM_from_SM_span_3pt'] = lsq([2 * x for x in LAD[1:]], o['rung_SM_span_med'][1:])[0]
                    o['single_partner_start_minus_rank0_med'] = [st.median([x for x in s if x is not None]) if any(x is not None for x in s) else None for s in s_part_first]
                    sp = [[R[65 + 2 * r] for R in per if R[82] != 0] for r in range(4)]
                    o['single_partner_done_med_by_rep'] = [st.median(s) if s else None for s in sp]
                srec['cells'].append(o)
        rec['steps'].append(srec)
    out['items'].append(rec)
if len(res_list) != len(M['metas']): out['LOST_ITEMS'] = len(M['metas']) - len(res_list)
OUTF = 'res_p05.json' if RAW.endswith('raw_p05_0.json') else 'res_' + os.path.basename(RAW).replace('raw_', '')
json.dump(out, open(OUTF, 'w'), indent=1)
for it in out['items']:
    print('==', it['item'], it['ok'], it['error'])
    for s in it['steps']:
        print('  --', s['func'], s['grid'], s.get('error', ''))
        for o in s['cells']:
            if s['func'].startswith('mm3'):
                print(f"   {o['form']:6s} {o['mod']:5s} M{o['M']:3d} N{o['N']:3d} ni{o['nissue']} {o['tag']:10s} SMabs {o['cy_per_mma_SM_abs']} rm {o['cy_per_mma_SM_rungmed']} rel {o['cy_per_mma_SM_relmax']} warp {o['cy_per_mma_warp']} skew {o['last_rung_start_skew']} spread {o['last_rung_finish_spread']} 1st {o['last_rung_first_finisher']} last {o['last_rung_last_finisher']} bad {o['nbad_lanes_per_issuer']} sen {o['nsentinel_lanes_per_issuer']} of {o['lanes_checked_per_issuer']} dump {o['cta0_dump']}")
            else:
                print(f"   {o['form']} M{o['M']} N{o['N']} want{o['want']} hist {o['ctas_per_sm_hist']} tmo {o['timeouts']} bad {o['bad']} nmma {o['nmma_by_rank']} rungs {o['rung_done_med_per_cta']} cta {o['cy_per_mma_cta_slope_of_rung_medians']:.3f} single r0 {o['single_rank0_done_med_by_rep']}"
                      + (f" ov {o['rung_overlap_frac_med']} min {o['rung_overlap_frac_min']} skew {o['rung_start_skew_cy_med']} p90 {o['rung_start_skew_cy_p90']} lead {o['rung_partner_start_minus_rank0_med']} SMspan {o['rung_SM_span_med']} SMcy {o['cy_per_mma_SM_from_SM_span']:.3f} 3pt {o['cy_per_mma_SM_from_SM_span_3pt']:.3f} s_lead {o['single_partner_start_minus_rank0_med']} s_part {o['single_partner_done_med_by_rep']}" if o['want'] == 2 else ''))
