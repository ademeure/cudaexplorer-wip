"""mk_results.py: derived tables (res_p14.json) + verdicts.json from sum_cm.json, res_cm.json, res_mv.json, verdicts_core5.json."""
import json
S = json.load(open('sum_cm.json')); RC = json.load(open('res_cm.json')); MV = json.load(open('res_mv.json'))
out = dict(streams=[], seq=[], handoff=[])
for kk, d in S.items():
    for k, g in d.items():
        if k.endswith('_streams'):
            N = int(k[1:].split('_')[0])
            ma, mc, ca, cc, w = g['mma_m0'], g['mma_m2'], g['cp_m1'], g['cp_m2'], g['window_m2']
            rows = []
            for i in range(3):
                alone_max = max(ma['done'][i], ca['done'][i]); alone_sum = ma['done'][i] + ca['done'][i]
                rows.append(dict(n_mma=ma['x'][i], n_cp=ca['x'][i], mma_alone=ma['done'][i], cp_alone=ca['done'][i], mma_conc=mc['done'][i], cp_conc=cc['done'][i],
                                 window=w[i], alone_max=alone_max, alone_sum=alone_sum, overlap=round((alone_sum - w[i]) / (alone_sum - alone_max), 3)))
            out['streams'].append(dict(kernel=kk, N=N, mma_cy_alone=ma['slope'][0], mma_cy_conc=mc['slope'][0], cp_cy_alone=ca['slope'][0], cp_cy_conc=cc['slope'][0],
                                       skew_w1_minus_w0=g['skew_m2'][0], rungs=rows))
        if k.endswith('_seq'):
            N = int(k[1:].split('_')[0])
            c0m1, c4m0, c4m1 = g['kc0_mm1'], g['kc4_mm0'], g['kc4_mm1']
            c0m16, c4m16 = g['kc0_mm16'], g['kc4_mm16']
            lat1 = c0m1[2] - c0m1[0]           # MMA-loop start (tm) -> done, no copies
            par1 = max(c4m0[2], c4m1[0] + lat1)    # parallel: copies and the MMA complete independently
            ser1 = c4m0[2] - 46 + lat1             # serial: MMA starts when the copies are complete (done - 46-cy commit->observe floor, §5.7)
            lat16 = c0m16[2] - c0m16[0]
            par16 = max(c4m0[2], c4m16[0] + lat16); ser16 = c4m0[2] - 46 + lat16
            out['seq'].append(dict(kernel=kk, N=N, grid={kx: dict(tm=v[0], t1=v[1], done=v[2]) for kx, v in g.items()},
                                   one_mma=dict(measured=c4m1[2], parallel_pred=par1, serial_pred=ser1),
                                   sixteen_mma=dict(measured=c4m16[2], parallel_pred=par16, serial_pred=ser16)))
        if k.endswith('_handoff'):
            N = int(k[1:].split('_')[0])
            out['handoff'].append(dict(kernel=kk, N=N, **{nm: dict(steps=h['steps'], done=h['done'], issue=h['issue'], cy_per_step=h['slope'][0], icpt=h['slope'][1], resid=h['slope'][2], value_ok=h['value_ok']) for nm, h in g.items()}))
json.dump(out, open('res_p14.json', 'w'), indent=1)
for s in out['streams']:
    print(f"{s['kernel']:20s} N{s['N']:<3} MMA {s['mma_cy_alone']:.3f}->{s['mma_cy_conc']:.3f}  CP {s['cp_cy_alone']:.3f}->{s['cp_cy_conc']:.3f}  overlap(top rung) {s['rungs'][2]['overlap']}  window {s['rungs'][2]['window']} max {s['rungs'][2]['alone_max']} sum {s['rungs'][2]['alone_sum']}")
for s in out['seq']:
    print(f"{s['kernel']:20s} N{s['N']:<3} 4cp+1MMA {s['one_mma']}  4cp+16MMA {s['sixteen_mma']}")
for h in out['handoff']:
    print(f"N{h['N']:<3}", {nm: round(h[nm]['cy_per_step'], 3) for nm in ('h0', 'h1', 'h2', 'hm', 'hc')})
