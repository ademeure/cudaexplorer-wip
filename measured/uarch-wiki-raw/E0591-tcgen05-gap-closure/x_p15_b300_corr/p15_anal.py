"""p15_anal.py: decode raw/p15_all_0.json (one B300 batch, 34 items) against items.pkl / ff_expect.pkl / predictions.json.
Writes res_c1_cg2.json, res_c3_sem.json, res_c5.json (per-cell results, per-rung ladder data for every rate)."""
import sys, json, pickle, math, statistics, struct
import numpy as np
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, '.')
from kbrun import fetch, u32s
import cg2blib as CB
from cfglib import decode_res
from sweep import summarise
P = pickle.load(open('items.pkl', 'rb')); FF = pickle.load(open('ff_expect.pkl', 'rb'))
PRED = json.load(open('predictions.json'))['predictions']
raw = json.load(open('raw/p15_all_0.json'))
RES = raw['results']
SENT = 0x7fc0dead
E4 = {}
def e4m3_val(c):
    e = (c >> 3) & 0xf; m = c & 7
    return m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
for c in range(1, 0x7f): E4.setdefault(e4m3_val(c), c)
def err(r): return dict(error=str(r.get('error'))[:300], error_envelope=(json.dumps(r.get('error_envelope'))[:600] if r.get('error_envelope') else None))

c1, c3, c5 = [], [], []
for idx, (r, (sec, meta)) in enumerate(zip(RES, P['metas'])):
    gpu = (r.get('gpu') or {}).get('device_name')
    if sec == 'C1':
        if not r.get('ok') or not r.get('outputs'):
            for m, row in meta:
                o = dict(m); o.update(err(r)); o['item'] = idx; c1.append(o)
            continue
        rw = u32s(fetch(r['outputs'][1])); dw = u32s(fetch(r['outputs'][2]))
        Dd = CB.decode(rw, dw, len(meta))
        for i, (m, row) in enumerate(meta):
            o = CB.summarise_cell(m, Dd[i]); o['item'] = idx; o['gpu'] = gpu
            key = f"C1 {m['form']} {m['kind']} K{m['K']} M{m['M']} N{m['N']} {m['tag']}".strip()
            pr = PRED[key]; o['pred'] = pr
            o['gate_pass'] = (o['bad_val_r0'] == pr['bad_val_per_rank'] and o['bad_val_r1'] == pr['bad_val_per_rank']
                              and o['bad_sent_r0'] == 0 and o['bad_sent_r1'] == 0 and o['nmma_ok'] and o['tag_ok'])
            o['v_cl0_float'] = [struct.unpack('<f', struct.pack('<I', v & 0xffffffff))[0] for v in o['v_cl0'][:4]]
            o['per_mma_cl0'] = [v / o['nmma_host'][0] for v in o['v_cl0_float']]
            if 'cy' in o: o['MAC_per_cy_per_SM'] = m['M'] * m['N'] * m['K'] / o['cy'] / 2
            o.pop('per_cluster', None)
            c1.append(o)
    elif sec == 'C3':
        if not r.get('ok') or not r.get('outputs'):
            for t in meta:
                o = {k: v for k, v in t.items() if k != 'cfg'}; o.update(err(r)); o['item'] = idx; c3.append(o)
            continue
        D = np.array(u32s(fetch(r['outputs'][1])), np.uint32).reshape(-1, 128, 256)
        T = u32s(fetch(r['outputs'][2]))
        for i, t in enumerate(meta):
            o = {k: v for k, v in t.items() if k != 'cfg'}; o['item'] = idx; o['gpu'] = gpu
            o['tim'] = T[3 * i:3 * i + 3]
            Di = D[i]; N = t['N']
            o['sentinel_kept'] = int(np.sum(Di[:, N:] == SENT)); o['sentinel_cells'] = 128 * (256 - N)
            f = Di[:, :N].view(np.float32)
            if t['exp'] == 'FF':
                e = FF[t['name']]
                o['match'] = int(np.sum(f == e['exp'])); o['cells'] = int(e['exp'].size)
                o['match_rival_K'] = int(np.sum(f == e['rival']))
                if 'decoy' in e: o['match_decoy_smemA'] = int(np.sum(f == e['decoy']))
                o['max_abs_err'] = float(np.max(np.abs(f.astype(np.float64) - e['exp'])))
                o['pass'] = o['match'] == o['cells'] and o['sentinel_kept'] == o['sentinel_cells']
            else:
                # decode every D word: D/16 = e4m3 value -> code -> (window column, byte)
                w0 = t['win'][0]
                dec = {}
                bad = 0
                for m in range(128):
                    for n in range(N):
                        v = float(f[m, n]) / 16.0
                        if v == 0.0: d = 'zero'
                        else:
                            c = E4.get(v)
                            d = 'raw' if c is None else ((c - 1) // 4 + w0, (c - 1) % 4)
                        grp = (m // 32) if t['sfa_probe'] else (n // 32)
                        dec.setdefault(grp, {}).setdefault(str(d), 0); dec[grp][str(d)] += 1
                o['decode_by_group'] = {str(g): v for g, v in dec.items()}
                # observed column per group (unique?)
                obs = {}
                for g, v in dec.items():
                    ks = list(v)
                    obs[g] = ks[0] if len(ks) == 1 else ks
                o['observed'] = {str(g): v for g, v in obs.items()}
                if t['exp'] == 'OR':
                    s = t['s']; O = PRED[t['name']]['O']
                    exp_cols = {g: (384 + g if s < 4 else 384 + O + g) for g in range(math.ceil(N / 32))}
                    byte = s if s < 4 else s - 4
                    o['pred'] = {str(g): str((c, byte)) for g, c in exp_cols.items()}
                    o['pass'] = all(obs.get(g) == str((c, byte)) for g, c in exp_cols.items()) and o['sentinel_kept'] == o['sentinel_cells']
                    if s >= 4:
                        offs = set()
                        for g in range(math.ceil(N / 32)):
                            x = obs.get(g)
                            if isinstance(x, str) and x.startswith('('):
                                col = int(x.strip('()').split(',')[0]); offs.add(col - 384 - g)
                        o['O_observed'] = sorted(offs)
                else:   # ALctl / AL
                    base = t['sfa_rel'] if t['sfa_probe'] else t['sfb_rel']
                    ng = 4 if t['sfa_probe'] else math.ceil(N / 32)
                    o['pred_exact'] = {str(g): str((base + g, 0)) for g in range(ng)}
                    o['honoured_exactly'] = all(obs.get(g) == str((base + g, 0)) for g in range(ng))
                    cols = {}
                    for g in range(ng):
                        x = obs.get(g)
                        if isinstance(x, str) and x.startswith('('): cols[str(g)] = int(x.strip('()').split(',')[0])
                    o['observed_cols'] = cols
            c3.append(o)
    else:   # C5
        o = dict(name=meta['name'], func=meta['func'], fills=meta['fills'], cells=[m for m, _ in meta['cells']], item=idx, gpu=gpu)
        if not r.get('ok') or not r.get('outputs'):
            o.update(err(r)); c5.append(o); continue
        rows = [row for _, row in meta['cells']]
        Dr = decode_res(u32s(fetch(r['outputs'][1])), len(rows), 148, rows)
        s = summarise([dict(m) for m, _ in meta['cells']], rows, Dr, 148)
        for k, x in enumerate(s):
            x['v0_hex'] = '0x%08x' % Dr[k][0]['v0']; x['bad_cta0'] = Dr[k][0]['bad']
        o['summ'] = s; c5.append(o)

json.dump(dict(raw='raw/p15_all_0.json', cells=c1), open('res_c1_cg2.json', 'w'), indent=1, default=str)
json.dump(dict(raw='raw/p15_all_0.json', cells=c3), open('res_c3_sem.json', 'w'), indent=1, default=str)
json.dump(dict(raw='raw/p15_all_0.json', cells=c5), open('res_c5.json', 'w'), indent=1, default=str)

print('=== C1 cta_group::2 (gate per rank: bad_val/bad_sent; single = short-section medians)')
for o in c1:
    k = f"{o['form']:14s} {o['kind']:5s} K{o['K']} M{o['M']} N{o['N']:3d} W{o['W']:3d} {o.get('tag','')}"
    if 'error' in o: print(k, 'ERROR', o['error'][:110]); continue
    print(k, f"cy {o.get('cy', float('nan')):.3f} [{o.get('cy_min', 0):.2f},{o.get('cy_max', 0):.2f}] rungs {o.get('rung_done_med')} "
          f"short {o.get('short_done_med')} r1 {[round(x) for x in o.get('short_done_r1_med', [])]} gate v{o['bad_val_r0']}/{o['bad_val_r1']} s{o['bad_sent_r0']}/{o['bad_sent_r1']} "
          f"pred_v {o['pred']['bad_val_per_rank']} pass {o['gate_pass']} per_mma {o['per_mma_cl0']}")
print('=== C3 semantics')
for o in c3:
    k = o['name']
    if 'error' in o: print(k, 'ERROR', o['error'][:110]); continue
    if o['exp'] == 'FF':
        print(k, 'match %d/%d rivalK %d decoy %s maxerr %g sentinel %d/%d PASS %s' % (o['match'], o['cells'], o['match_rival_K'], o.get('match_decoy_smemA'),
              o['max_abs_err'], o['sentinel_kept'], o['sentinel_cells'], o['pass']))
    elif o['exp'] == 'OR':
        print(k, 'obs', o['observed'], 'pred', o['pred'], 'O_obs', o.get('O_observed'), 'PASS', o['pass'], 'sent', o['sentinel_kept'] == o['sentinel_cells'])
    else:
        print(k, 'obs', o['observed'], 'exact', o['honoured_exactly'], 'cols', o['observed_cols'])
print('=== C5')
for o in c5:
    if 'error' in o: print(o['name'], 'ERROR', o['error'][:120]); continue
    for x in o['summ']:
        print(o['name'], x['tag'], 'cy', x.get('cy'), 'single', x.get('single_done'), 'bad', x.get('bad'), 'v0', x.get('v0'), x['v0_hex'])
