"""dec16.py <gpu> <label> : decode raw_<label>.json with plan_<gpu>.json into res_<label>.json (per-cell records incl. per-rung ladder data).
Pure CPU: re-runnable on the saved raw JSON (volume outputs were inlined by kbrun.run_batch)."""
import sys, json, statistics, struct
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, '.')
from kbrun import fetch, u32s
from cfglib import decode_res, f32bits
from sweep import summarise, lsq
GPU, LABEL = sys.argv[1], sys.argv[2]
G = 148
P = json.load(open(sys.argv[3] if len(sys.argv) > 3 else f'plan_{GPU}.json'))
R = json.load(open(f'raw_{LABEL}.json'))
def f32(b): return struct.unpack('<f', struct.pack('<I', b & 0xffffffff))[0]
def unhex(row): return [int(x, 16) for x in row]
out = dict(gpu=GPU, label=LABEL, shas=P['shas'], submission=R.get('_submission_id'), modal_wait_s=R.get('modal_wait_s'), items={})
for it, res in zip(P['items'], R['results']):
    nm = it['item']
    gpu = res.get('gpu') or {}
    rec = dict(ok=res.get('ok'), device=gpu.get('device_name'), uuid=gpu.get('uuid'), clocks=(gpu.get('clocks_mhz') or {}).get('current'),
               error=None if res.get('ok') else str(res.get('error'))[:600], cells=[])
    if res.get('error_envelope'): rec['error_envelope'] = json.dumps(res['error_envelope'])[:1500]
    out['items'][nm] = rec
    if not res.get('ok') or not res.get('outputs'):
        for s in it['steps']:
            for c in s.get('cells', [{'meta': dict(tag=s.get('tag'))}]):
                o = dict(c['meta']); o['error'] = rec['error']; rec['cells'].append(o)
        continue
    RES = u32s(fetch(res['outputs'][1])); DMP = u32s(fetch(res['outputs'][2]))
    for s in it['steps']:
        t = s['type']; w0 = s['res_off'] // 4; W = RES[w0:w0 + s['res_words']]
        if t == 'tcmma':
            metas = [c['meta'] for c in s['cells']]; rows = [unhex(c['row']) for c in s['cells']]
            n = len(rows)
            D = decode_res(W, n, G, rows)
            summ = summarise(metas, rows, D, G)
            d0 = s['dump_off'] // 4; dmp = DMP[d0:d0 + s['dump_words']]
            for k, o in enumerate(summ):
                lanes = [(dmp[(k * 128 + tt) * 2], dmp[(k * 128 + tt) * 2 + 1]) for tt in range(128)]
                o['cta0_distinct_col0'] = sorted({'0x%08x' % a for a, _ in lanes}); o['cta0_distinct_colN'] = sorted({'0x%08x' % b for _, b in lanes})
                o['single_cta0'] = D[k][0]['short']; o['smids'] = len({D[k][b]['smid'] for b in range(G)})
                nmma = None
                if 'sbo' in o:
                    lad = [(rows[k][13] >> (8 * p)) & 0xff for p in range(4)]; nr = (rows[k][14] >> 8) & 0xff or 3
                    nmma = 1 + 16 * nr * sum(lad) + 4 * (rows[k][15] & 0xff)   # clear + ladder + 4 single reps (gen_mma.py)
                    want = f32bits(f32(rows[k][12]) * nmma); o['nmma'] = nmma
                    o['cta0_bad_lanes_col0'] = [tt for tt, (a, b) in enumerate(lanes) if a != want]
                    o['cta0_bad_lane_values_f32'] = sorted({f32(a) for tt, (a, b) in enumerate(lanes) if a != want})
                    o['cta0_good_value_f32'] = f32(want)
                o['fills_scalars'] = ['0x%08x' % x for x in s['fills']]
                rec['cells'].append(o)
        elif t == 'mm2':
            n = len(s['cells']); d0 = s['dump_off'] // 4; dmp = DMP[d0:d0 + s['dump_words']]
            for c, cl in enumerate(s['cells']):
                o = dict(cl['meta']); r = unhex(cl['row']); o['func'] = s['func']
                o['dump_lanes_0_32_64_96'] = ['0x%08x' % x for x in dmp[4 * c:4 * c + 4]]
                o['dump_f32'] = [f32(x) for x in dmp[4 * c:4 * c + 4]]
                if o.get('role') == 'readback':
                    if o['expect_bits'] is not None:
                        o['match'] = all(x == o['expect_bits'] for x in dmp[4 * c:4 * c + 4])
                    else:
                        o['differs_from_issuer_value'] = all(x != o['issuer_value_bits'] for x in dmp[4 * c:4 * c + 4])
                    rec['cells'].append(o); continue
                lad = [(r[13] >> (8 * p)) & 0xff for p in range(4)]; ni = r[12]
                per_cta, per_warp, ymaxs = [], [], []
                for b in range(G):
                    tmax = []
                    for wp in range(ni):
                        Rw = W[256 * (b * n + c) + 64 * wp: 256 * (b * n + c) + 64 * wp + 64]
                        xs = [16 * l for l in lad]; ys = [statistics.median([Rw[2 * (p * 4 + rr) + 1] for rr in range(3)]) for p in range(4)]
                        sl, a, _ = lsq(xs, ys); per_warp.append(sl); tmax.append(ys)
                    ymax = [max(tt[p] for tt in tmax) for p in range(4)]; ymaxs.append(ymax)
                    sl, a, _ = lsq([16 * l for l in lad], ymax); per_cta.append((sl / ni, a))
                rung = [statistics.median(y[p] for y in ymaxs) for p in range(4)]
                sl, icpt, resid = lsq([16 * l for l in lad], rung)
                o.update(cy_per_mma_SM=statistics.median(x[0] for x in per_cta), cy_rng=(min(x[0] for x in per_cta), max(x[0] for x in per_cta)),
                         icpt_med=statistics.median(x[1] for x in per_cta), icpt_of_rung_med=icpt, resid=resid,
                         cy_per_mma_warp=statistics.median(per_warp), ladder_mma=[16 * l for l in lad], rung_ymax_med=rung,
                         v0_ok=all(x == f32bits(o['expect_v0']) for x in dmp[4 * c:4 * c + 4]))
                rec['cells'].append(o)
        elif t == 'clk':
            prm = s['prm']; nwin = min(prm[2], 13)
            ctas = []
            for b in range(G):
                O = W[64 * b:64 * b + 64]
                if O[63] != 0x600d: ctas.append(None); continue
                c0 = O[4] | (O[5] << 32); g0 = O[6] | (O[7] << 32)
                wins = []; pc, pg = c0, g0
                for w in range(nwin):
                    c = O[8 + 4 * w] | (O[9 + 4 * w] << 32); g = O[10 + 4 * w] | (O[11 + 4 * w] << 32)
                    wins.append(dict(dcy=c - pc, dns=g - pg, ghz=(c - pc) / (g - pg) if g > pg else None)); pc, pg = c, g
                nmma = O[1] | (O[2] << 32)
                tot_cy = pc - c0; tot_ns = pg - g0
                ctas.append(dict(smid=O[0], nmma=nmma, tot_cy=tot_cy, tot_ns=tot_ns, ghz_total=tot_cy / tot_ns if tot_ns else None,
                                 cy_per_mma=tot_cy / nmma if nmma else None, D00=f32(O[60]), D0N=f32(O[61]), D96=f32(O[62]),
                                 D_ok=(O[60] == f32bits(16.0 * nmma) and O[61] == f32bits(16.0 * nmma) and O[62] == f32bits(16.0 * nmma)) if nmma else None,
                                 win_ghz=[x['ghz'] for x in wins], win_ns=[x['dns'] for x in wins]))
            good = [x for x in ctas if x]
            allw = sorted(g for x in good for g in x['win_ghz'] if g)
            o = dict(tag=s['tag'], mode=prm[0], window_ns=prm[1], nwin=nwin, nctas=len(good), n_smids=len({x['smid'] for x in good}),
                     ghz_total_med=statistics.median(x['ghz_total'] for x in good), ghz_total_min=min(x['ghz_total'] for x in good),
                     ghz_total_max=max(x['ghz_total'] for x in good),
                     ghz_window_med=statistics.median(allw), ghz_window_p1=allw[len(allw) // 100], ghz_window_p99=allw[99 * len(allw) // 100],
                     ghz_window_min=allw[0], ghz_window_max=allw[-1],
                     ghz_per_window_index_med=[statistics.median(x['win_ghz'][w] for x in good) for w in range(nwin)],
                     win_ns_med=statistics.median(n_ for x in good for n_ in x['win_ns']),
                     nmma_med=statistics.median(x['nmma'] for x in good),
                     cy_per_mma_med=statistics.median(x['cy_per_mma'] for x in good) if prm[0] == 1 else None,
                     D_ok_ctas=sum(1 for x in good if x['D_ok']) if prm[0] == 1 else None,
                     cta0=good[0])
            rec['cells'].append(o)
        elif t == 'tm':
            nw = s['nw']; per = {b: [] for b in range(6)}
            for cta in range(G):
                for wp in range(nw):
                    O = W[(cta * nw + wp) * 64:(cta * nw + wp) * 64 + 64]
                    for rep in range(1, 8):
                        for b in range(6): per[b].append(O[rep * 8 + b])
            med = {b: statistics.median(per[b]) for b in range(6)}
            bpo = 128 * s['num']
            ld_cy = (med[2] - med[1]) / 4; st_cy = (med[5] - med[4]) / 4
            p = lambda L, q: sorted(L)[int(q * (len(L) - 1))]
            rec['cells'].append(dict(tag=s['tag'], num=s['num'], nw=nw, rep=s['rep'], ld_lat=med[0], ld4=med[1], ld8=med[2], st_lat=med[3],
                                     st4=med[4], st8=med[5], ld_cy_per_op=ld_cy, st_cy_per_op=st_cy,
                                     ld_B_per_cy_SM=nw * bpo / ld_cy if ld_cy > 0 else None,
                                     ld_lat_p10_p90=(p(per[0], .1), p(per[0], .9)), st_lat_p10_p90=(p(per[3], .1), p(per[3], .9)),
                                     n_samples=len(per[0])))
if 'clktm' in out['items']:   # p16b.py single mixed item -> the same 'clk' / 'tm' views an16.py reads
    r = out['items'].pop('clktm')
    for nm, pre in (('clk', 'clk_'), ('tm', 'tm_')):
        out['items'][nm] = dict(r, cells=[c for c in r['cells'] if str(c.get('tag', '')).startswith(pre)])
json.dump(out, open(f'res_{LABEL}.json', 'w'), indent=1)
for nm, rec in out['items'].items():
    print(f"== {nm}: ok={rec['ok']} {rec['device']} {rec['uuid']} clocks={rec['clocks']} cells={len(rec['cells'])} {rec['error'] or ''}"[:400])
