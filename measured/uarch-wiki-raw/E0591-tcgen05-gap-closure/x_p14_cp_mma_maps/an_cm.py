"""an_cm.py [raw_main.json]: decode C1 (UTCCP || MMA streams, seq discriminator) and C2 (hand-off) -> res_cm.json.
Per row: per-rep medians over CTAs (reps 1..n-1; rep 0 kept in the raw per-rung data), values vs expectation."""
import sys, json, struct, statistics as st
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, '.')
from kbrun import fetch, u32s
from sweep import lsq
from p14cfg import GRID, nmma
raw = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'raw_main.json'))
keys = raw['keys']; res = raw['raw']['results']
def d(a, b): return (b - a) & 0xffffffff
def f32(u): return struct.unpack('<f', struct.pack('<I', u))[0]
def med(x): return st.median(x) if x else None
out = {}
for key, r in zip(keys, res):
    if key['item'] not in ('C1', 'C2'): continue
    if not r.get('ok'):
        out[key['item']] = dict(error=str(r.get('error'))[:300]); continue
    for s, (kern, metas) in enumerate(key['steps']):
        W = u32s(fetch(r['outputs'][3 * s + 1])); DMP = u32s(fetch(r['outputs'][3 * s + 2]))
        n = len(metas); rows = []
        for c, m in enumerate(metas):
            per = {k: [] for k in ('mma_issue', 'mma_done', 'cp_issue', 'cp_done', 'window', 'skew', 'seq_cp_issue', 'seq_t1', 'seq_done', 'h_issue', 'h_done')}
            rawrep = []
            bad, v0s, v1s = [], set(), set()
            for b in range(GRID):
                R = W[64 * (b * n + c): 64 * (b * n + c) + 64]
                bad.append(R[60]); v0s.add(R[61]); v1s.add(R[62])
                for rp in range(m['nreps']):
                    a0, am, a1, a2, b0, b1, b2 = R[8 * rp: 8 * rp + 7]
                    rawrep.append([b, rp, a0, am, a1, a2, b0, b1, b2])
                    if rp == 0: continue
                    mo = m['mode']
                    if mo in (0, 2): per['mma_issue'].append(d(a0, a1)); per['mma_done'].append(d(a0, a2))
                    if mo in (1, 2): per['cp_issue'].append(d(b0, b1)); per['cp_done'].append(d(b0, b2))
                    if mo == 2:
                        t0 = min(a0, b0) if abs(a0 - b0) < 2 ** 31 else max(a0, b0)
                        per['window'].append(max(d(t0, a2), d(t0, b2))); per['skew'].append(((b0 - a0 + 2 ** 31) & 0xffffffff) - 2 ** 31)
                    if mo == 3: per['seq_cp_issue'].append(d(a0, am)); per['seq_t1'].append(d(a0, a1)); per['seq_done'].append(d(a0, a2))
                    if mo >= 5: per['h_issue'].append(d(a0, a1)); per['h_done'].append(d(a0, a2))
            row = dict(m, nmma=nmma(m), medians={k: med(v) for k, v in per.items() if v},
                       minmax={k: [min(v), max(v)] for k, v in per.items() if v}, mismatches_per_cta=sorted(set(bad)),
                       v0=sorted(f32(x) for x in v0s), v1=sorted(f32(x) for x in v1s))
            if key['item'] == 'C2':
                e = key['expect'][c]
                lanes = [f32(DMP[(c * 128 + t) * 2 + k]) for t in range(128) for k in range(2)]
                row.update(expect_D=e, value_ok=(row['v0'] == [e] and row['v1'] == [e] and all(x == e for x in lanes)),
                           cta0_lanes_bad=sum(x != e for x in lanes))
            else:
                e = 17.0 * row['nmma'] if m['wrong_expect'] else 16.0 * row['nmma']
                row.update(expect_D=16.0 * row['nmma'], value_ok=(row['v0'] == [16.0 * row['nmma']] and row['v1'] == [16.0 * row['nmma']]))
            row['raw_reps'] = rawrep
            rows.append(row)
        out.setdefault(key['item'], {})[kern] = rows
json.dump(out, open('res_cm.json', 'w'), indent=0)

# summaries: rates (slopes over the 3 rungs) alone vs concurrent; seq discriminator; hand-off per-step cost
summ = {}
for item, ks in out.items():
    if 'error' in ks: print(item, ks); continue
    for kern, rows in ks.items():
        S = summ.setdefault(item + ':' + kern, {})
        for N in sorted({r['N'] for r in rows}):
            rs = [r for r in rows if r['N'] == N and not r['wrong_expect']]
            g = {}
            for mo in (0, 1, 2):
                rr = [r for r in rs if r['mode'] == mo]
                if len(rr) < 3: continue
                if mo in (0, 2):
                    xs = [r['mi'] * 16 for r in rr]; ys = [r['medians']['mma_done'] for r in rr]; g[f'mma_m{mo}'] = dict(x=xs, done=ys, slope=lsq(xs, ys))
                if mo in (1, 2):
                    xs = [r['ci'] * 8 for r in rr]; ys = [r['medians']['cp_done'] for r in rr]; g[f'cp_m{mo}'] = dict(x=xs, done=ys, slope=lsq(xs, ys))
                if mo == 2: g['window_m2'] = [r['medians']['window'] for r in rr]; g['skew_m2'] = [r['medians']['skew'] for r in rr]
            if g: S[f'N{N}_streams'] = g
            sq = {f"kc{r['kc']}_mm{r['mm']}": [r['medians'].get('seq_cp_issue'), r['medians'].get('seq_t1'), r['medians'].get('seq_done')] for r in rs if r['mode'] == 3}
            if sq: S[f'N{N}_seq'] = sq
            hs = {}
            for mo, nm in ((5, 'h0'), (6, 'h1'), (7, 'h2'), (8, 'hm'), (9, 'hc')):
                rr = [r for r in rs if r['mode'] == mo]
                if len(rr) >= 2:
                    xs = [r['hiters'] * 4 for r in rr]; ys = [r['medians']['h_done'] for r in rr]
                    hs[nm] = dict(steps=xs, done=ys, issue=[r['medians']['h_issue'] for r in rr], slope=lsq(xs, ys), value_ok=[r['value_ok'] for r in rr])
            if hs: S[f'N{N}_handoff'] = hs
        S['values'] = dict(rows=len(rows), ok=sum(r['value_ok'] for r in rows if not r['wrong_expect']),
                           neg_control=[(r['mismatches_per_cta'], r['v0']) for r in rows if r['wrong_expect']])
json.dump(summ, open('sum_cm.json', 'w'), indent=1)
print(json.dumps(summ, indent=0)[:12000])
