"""build_rates.py <out.json> : collect every published E0580 rate with its per-rung data in the format wiki/tools/experiment_ladder.py
reads (rule 4a): {"records": [{id, cy, M: [ladder x-values], per_warp: [{elapsed: [...]}], unit, source}]}.
MMA ladders: M = MMAs per rung, elapsed = CTA-median of the rep-median done time (t2 - t0) per rung (rung_done_med).
Multi-issuer: elapsed = CTA-median of max-over-warps done time per rung (rung_ymax_med); cy = slope / nissue.
TMEM: M = ops per rung (4, 8), elapsed = median ld4/ld8 (st4/st8) block times; cy = per-op slope."""
import json, sys, os
recs = []
def add(id_, cy, M, el, unit, src, **kw):
    r = dict(id=id_, cy=cy, M=M, per_warp=[dict(elapsed=el)], unit=unit, source=src); r.update(kw); recs.append(r)
for fn in ['res_bf16_ss.json', 'res_fmt_ss.json', 'res_fmt_ts.json', 'res_fmt_ws.json', 'res_sp_ss.json', 'res_sp_ts.json',
           'res_sp_wsiso.json', 'res_cg2.json']:
    if not os.path.exists(fn): continue
    for o in json.load(open(fn))['summ']:
        if 'error' in o or 'rung_done_med' not in o: continue
        id_ = '/'.join(str(o.get(k)) for k in ('form', 'kind', 'M', 'N') if o.get(k) is not None)
        add(fn[4:-5] + ':' + id_, o['cy'], o['ladder_mma'], o['rung_done_med'],
            'cy per MMA instruction per SM' if 'cg2' not in fn else 'cy per 2-CTA MMA per SM pair', fn,
            issue_elapsed=o.get('rung_issue_med'), nctas=o.get('nctas'))
for fn in ['res_mm2_multi.json', 'res_mm2_coll.json']:
    if not os.path.exists(fn): continue
    for o in json.load(open(fn)):
        if 'error' in o or 'rung_ymax_med' not in o: continue
        id_ = '/'.join(str(o.get(k)) for k in ('form', 'mod', 'M', 'N', 'nissue') if o.get(k) is not None)
        add(fn[4:-5] + ':' + id_, o['cy_per_mma_SM'], o['ladder_mma'], o['rung_ymax_med'],
            'cy per MMA per SM (elapsed = max over issuing warps; cy = slope/nissue)', fn, nissue=o.get('nissue'), divisor=o.get('nissue') or 1)
tm = 'res_tm_32x32b_16x64b_16x128b_16x256b_16x32bx2_v2.json'
if os.path.exists(tm):
    for o in json.load(open(tm)):
        if 'error' in o: continue
        id_ = f"{o['shape']}/x{o['num']}{'/pk' if o['pack'] else ''}/nw{o['nw']}"
        add('tm:LD:' + id_, o['ld_cy_per_op'], [4, 8], [o['ld4'], o['ld8']], 'cy per LDTM per warp (nw warps concurrent)', tm)
        add('tm:ST:' + id_, o['st_cy_per_op'], [4, 8], [o['st4'], o['st8']], 'cy per STTM per warp (nw warps concurrent)', tm)

# agent topic dirs (x_*): any record carrying ladder_mma + per-rung medians and a rate
import glob
SKIP = ('/raw', 'prior_v/', 'k96_analysis', '_vals.json', '.compact.json')
RATE = ('cy', 'cy_per_mma_SM', 'cy_per_mma', 'cy_per_op', 'slope')
def walk(o, path, fn):
    if isinstance(o, dict):
        lad = o.get('ladder_mma')
        el = next((o[k] for k in ('rung_done_med', 'rung_ymax_med', 'rung_done_med_per_warp') if isinstance(o.get(k), list)), None)
        rk = next((k for k in RATE if isinstance(o.get(k), (int, float)) and not isinstance(o.get(k), bool)), None)
        if isinstance(lad, list) and el is not None and rk and len(lad) == len(el) and all(isinstance(x, (int, float)) for x in el):
            tag = ','.join(f'{k}={o[k]}' for k in ('form', 'kind', 'mod', 'mode', 'shape', 'M', 'N', 'nissue', 'ni', 'grp', 'cell', 'name') if k in o and isinstance(o[k], (str, int, float)))
            src = fn
            comp = fn[:-5] + '.compact.json'
            if os.path.getsize('../' + fn) > 1_000_000 and os.path.exists('../' + comp): src = comp   # full file is sha256-listed only
            add(src + ':' + '/'.join(str(x) for x in path) + (f'[{tag}]' if tag else ''), o[rk], lad, el, f'cy ({rk}); see the source file for the per-cell unit', src)
            # multi-issuer / multi-CTA cells: elapsed is per issuing warp (or CTA) and the published per-SM cy = slope / k
            import numpy as _np
            sl = float(_np.polyfit(_np.array(lad, float), _np.array(el, float), 1)[0])
            if o[rk] and abs(sl - o[rk]) > max(0.02, 0.005 * abs(o[rk])):
                k = round(sl / o[rk])
                if k >= 2:
                    recs[-1]['divisor'] = k
                    d = sl / k - o[rk]
                    recs[-1]['note'] = (f'per-SM cy = OLS slope of (M, elapsed) / {k} concurrent issuers; slope {sl:.3f}' if abs(d) < 0.02 else
                        f'published cy = median over CTAs of the per-CTA slope / {k}; the OLS slope of the stored median rungs / {k} differs by {d:+.3f} cy')
        for k, v in o.items(): walk(v, path + [k], fn)
    elif isinstance(o, list):
        for i, v in enumerate(o): walk(v, path + [i], fn)
for fn in sorted(glob.glob('../x_*/**/*.json', recursive=True)):
    if any(k in fn for k in SKIP): continue
    try: o = json.load(open(fn))
    except Exception: continue
    walk(o, [], fn[3:])
json.dump(dict(experiment='E0590', note=__doc__, records=recs), open(sys.argv[1], 'w'), indent=0)
print(len(recs), 'records ->', sys.argv[1])
