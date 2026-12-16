#!/usr/bin/env python3
"""analyze.py [raw.json ...]: score every cell of plan_p01.json against its a-priori expectation; write res_p01.json + verdicts.json.
With --selftest: build a synthetic raw from the expected dumps (+ corrupted copies) and check the scorer can pass AND fail."""
import sys, json, base64, zlib, struct, statistics
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, '.')
import numpy as np
from p01lib import *
from cfglib import decode_res
from sweep import summarise

plan = json.load(open('plan_p01.json'))
VALS = {}
def vals(kind):
    if kind not in VALS: VALS[kind] = values(kind)
    return VALS[kind]

def out_bytes(e):
    if e.get('encoding') == 'zlib+b64': return zlib.decompress(base64.b64decode(e['data']))
    if 'data' in e: return base64.b64decode(e['data'])
    raise ValueError('no data: ' + json.dumps(e)[:200])

def u32(b): return np.frombuffer(b, dtype='<u4')

def sem_cell_eval(c, D):
    kind, M, N = c['kind'], c['M'], c['N']
    A, B = vals(kind)
    E1 = expected_dump(kind, M, N, A, B, nmma=1)
    En = expected_dump(kind, M, N, A, B, nmma=c.get('nmma', 1))
    bad, tot = score(D, En)
    o = dict(bad_words=bad, words=tot, passed=bad == 0)
    # breakdown: inside footprint vs outside
    lanes = sorted({dlane(m, M) for m in range(M)})
    mask = np.zeros((128, 256), bool); mask[np.ix_(lanes, range(N))] = True
    o['bad_in_footprint'] = int(((D != En) & mask).sum()); o['bad_outside'] = int(((D != En) & ~mask).sum())
    o['written_outside'] = int(((D != SENT) & ~mask).sum())
    o['cols_written'] = [int(x) for x in np.where((D != SENT).any(axis=0))[0][[0, -1]]] if (D != SENT).any() else []
    o['lanes_written'] = int((D != SENT).any(axis=1).sum())
    if c.get('negctl'):
        o['bad_vs_1mma_model'] = score(D, E1)[0]     # must be > 0 for the control to show the gate can fail
    else:   # host-side rival models: each must mismatch (shows the gate discriminates footprint and column map)
        riv = {}
        if N > 8: riv['N_minus_8'] = score(D, expected_dump(kind, M, N - 8, A, B))[0]
        if N + 8 <= 256: riv['N_plus_8'] = score(D, expected_dump(kind, M, N + 8, A, B))[0] if N + 8 <= 256 else None
        Es = E1.copy(); R = ref(kind, M, min(N + 1, 256), A, B)
        isint = KINDS[kind][5]
        for m in range(M):
            row = R[m, 1:N + 1] if N < 256 else np.r_[R[m, 1:N], R[m, :1]]
            Es[dlane(m, M), :N] = row.astype(np.int64).astype(np.int32).view(np.uint32) if isint else row.astype(np.float32).view(np.uint32)
        riv['col_shift_1'] = score(D, Es)[0]
        o['rival_bad_words'] = riv
    return o

def ws_cell_eval(c, D):
    N = c['N']; exp = struct.unpack('<I', struct.pack('<f', c['expect']))[0]
    E = np.full((128, 256), SENT, np.uint32); E[:, :N] = exp
    bad, tot = score(D, E)
    return dict(bad_words=bad, words=tot, passed=bad == 0, distinct_values=[hex(int(x)) for x in np.unique(D)[:6]])

def main(raws):
    results = []
    for raw in raws: results += raw.get('results') or []
    assert len(results) == len(plan), (len(results), len(plan))
    res, verdicts = [], []
    for p, r in zip(plan, results):
        g = dict(name=p['name'], grp=p['grp'], func=p['func'], art=p['art'], ok=bool(r.get('ok') and r.get('outputs')))
        if not g['ok']:
            g['error'] = str(r.get('error'))[:300]
            g['cells'] = p['cells']; res.append(g); continue
        if p['grp'] in ('S', 'B', 'C', 'A'):
            D = u32(out_bytes(r['outputs'][1])).reshape(-1, 128, 256)
            T = u32(out_bytes(r['outputs'][2])).reshape(-1, 3)
            cells = []
            for i, c in enumerate(p['cells']):
                o = dict(c); o.pop('unique', None)
                o.update(ws_cell_eval(c, D[i]) if p['grp'] == 'A' else sem_cell_eval(c, D[i]))
                o['tim'] = [int(x) for x in T[i]]
                cells.append(o)
            g['cells'] = cells
        else:
            rows = [c['row'] for c in p['cells']]
            w = list(u32(out_bytes(r['outputs'][1])))
            Dd = decode_res(w, len(rows), 148, rows)
            metas = [{k: v for k, v in c.items() if k != 'row'} for c in p['cells']]
            g['cells'] = summarise(metas, rows, Dd, 148)
        g['gpu'] = (r.get('gpu') or {}).get('device_name')
        res.append(g)
    return res

def selftest():
    """synthetic raw: S cells get their exact expected dump except one corrupted cell per item; checks pass/fail logic."""
    fake = []
    for p in plan:
        if p['grp'] not in ('S',): fake.append({'ok': False, 'error': 'selftest-skip'}); continue
        Ds = []
        for i, c in enumerate(p['cells']):
            A, B = vals(c['kind'])
            E = expected_dump(c['kind'], c['M'], c['N'], A, B, nmma=c.get('nmma', 1))
            if i == 1: E = expected_dump(c['kind'], c['M'], c['N'] + 8, A, B)       # corrupted: writes 8 columns beyond N
            if i == 2: E = E.copy(); E[5, 3], E[5, 4] = E[5, 4], E[5, 3]               # corrupted: two columns swapped in one lane
            Ds.append(E)
        Db = np.stack(Ds).astype('<u4').tobytes()
        fake.append({'ok': True, 'outputs': [None, {'encoding': 'zlib+b64', 'data': base64.b64encode(zlib.compress(Db)).decode()},
                                             {'encoding': 'zlib+b64', 'data': base64.b64encode(zlib.compress(b'\0' * 12 * len(Ds))).decode()}]})
    res = main([{'results': fake}])
    for g in res:
        if g['grp'] != 'S': continue
        st = [c['passed'] for c in g['cells']]
        neg = [c for c in g['cells'] if c.get('negctl')][0]
        riv_ok = all(all(v > 0 for v in c['rival_bad_words'].values() if v is not None) for i, c in enumerate(g['cells']) if not c.get('negctl') and i not in (1, 2))
        print(g['name'], 'cell0 pass', st[0], 'cell1(N+8 writes) pass', st[1], 'cell2(swap) pass', st[2], 'all others pass',
              all(s for i, s in enumerate(st) if i not in (1, 2)), 'negctl bad_vs_1mma', neg['bad_vs_1mma_model'], 'rivals all fail', riv_ok)

if __name__ == '__main__':
    if '--selftest' in sys.argv: selftest(); sys.exit()
    files = [a for a in sys.argv[1:] if a.endswith('.json')] or ['raw_p01_0.json']
    res = main([json.load(open(f)) for f in files])
    json.dump(res, open('res_p01.json', 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    for g in res:
        if not g['ok']: print(f"{g['name']:30s} ERROR {g['error'][:150]}"); continue
        if g['grp'] in ('S', 'B', 'C', 'A'):
            npass = sum(c['passed'] for c in g['cells'] if not c.get('negctl'))
            nn = sum(1 for c in g['cells'] if not c.get('negctl'))
            neg = [c for c in g['cells'] if c.get('negctl')]
            print(f"{g['name']:30s} {npass}/{nn} pass" + (f"; negctl passes-as-2MMA {neg[0]['passed']} bad_vs_1mma {neg[0]['bad_vs_1mma_model']}" if neg else ''))
            for c in g['cells']:
                if not c['passed']: print('   FAIL', {k: c.get(k) for k in ('kind', 'M', 'N', 'bad_words', 'bad_in_footprint', 'bad_outside', 'written_outside', 'cols_written', 'lanes_written')})
        else:
            for c in g['cells']:
                print(f"{g['name']:30s} {c.get('kind')} N{c.get('N')} cy {c.get('cy')} single {c.get('single_done')} bad {c.get('bad')} v0 {c.get('v0')}")
