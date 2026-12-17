"""CPU-only re-derivation of the p05 two-CTA (two3_*) batch: per-SM-pair concurrency binning of the single-MMA latency,
SM-window per-SM cy (2/3/4-point), and the M64 stale-lane value-gate rule. Input raw/raw_p05_two.json + items_meta_p05_two.json."""
import json, base64, zlib, struct, sys, statistics as st
import numpy as np
from collections import Counter
P = '<scratch>/tc5/x_p05_issuers/'
def fetch(e):
    raw = base64.b64decode(e['data']); return zlib.decompress(raw) if e.get('encoding', '').startswith('zlib') else raw
def d(a, b): return ((int(a) - int(b) + 2 ** 31) % 2 ** 32) - 2 ** 31
def lsq(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
LAD = [32, 64, 128, 256]
LAW = {('h_ss', 128, 16): 39, ('h_ss', 128, 64): 48, ('h_ss', 128, 128): 64, ('h_ss', 128, 256): 128, ('h_ss', 64, 64): 32, ('h_ss', 64, 256): 128,
       ('h_ts', 128, 16): 9, ('h_ts', 128, 64): 32, ('h_ts', 128, 128): 64, ('h_ss_ak', 128, 16): 39, ('h_ss_ak', 128, 32): 40,
       ('h_ss_ak', 128, 64): 48, ('h_ss_ak', 64, 16): 23, ('h_ss_ak', 64, 64): 32}
meta = json.load(open(P + 'items_meta_p05_two.json')); raw = json.load(open(P + 'raw/raw_p05_two.json'))
outs = raw['results'][0]['outputs']
cells = []
for s in meta['metas'][0]['steps']:
    G = s['grid']; n = len(s['cells'])
    X3 = np.frombuffer(fetch(outs[s['out_idx'][1]]), dtype='<u4').astype(np.int64).reshape(G, n, 128)
    last128 = {}
    for c, m in enumerate(s['cells']):
        X = X3[:, c]; rank = X[:, 82]; smid = X[:, 100]; bad = X[:, 104]
        o = dict(func=s['func'], grid=G, form=m['form'], M=m['M'], N=m['N'], want=m['want'])
        o['bad_total'] = int(bad.sum()); o['timeouts'] = int(X[:, 101].sum())
        if m['M'] == 64 and G == 296:
            rule = Counter((int(rank[b]) != last128.get(b), int(bad[b])) for b in range(G))
            o['m64_bad_vs_rank_changed_since_last_M128'] = {f'changed={k[0]} bad={k[1]}': v for k, v in sorted(rule.items())}
        if m['M'] == 128:
            for b in range(G): last128[b] = int(rank[b])
        if G == 296:
            bysm = {}
            for b in range(G): bysm.setdefault(int(smid[b]), []).append(b)
            pairs = [v for v in bysm.values() if len(v) == 2]; o['pairs'] = len(pairs)
            span = [[] for _ in range(4)]; single = {r: [] for r in range(4)}; lead = {r: [] for r in range(4)}
            for a, bb in pairs:
                if rank[a] != 0: a, bb = bb, a
                for p in range(4):
                    sp = []
                    for r in range(3):
                        a0 = X[a, 32 + 2 * (p * 4 + r)]
                        a2 = d(X[a, 33 + 2 * (p * 4 + r)], a0); b0 = d(X[bb, 32 + 2 * (p * 4 + r)], a0); b2 = d(X[bb, 33 + 2 * (p * 4 + r)], a0)
                        sp.append(max(a2, b2) - min(0, b0))
                    span[p].append(st.median(sp))
                for r in range(4):
                    single[r].append(int(X[a, 65 + 2 * r]))
                    lead[r].append(None if (X[bb, 72 + 2 * r] == 0 and X[bb, 73 + 2 * r] == 0) else d(X[bb, 72 + 2 * r], X[a, 72 + 2 * r]))
            sm = [st.median(x) for x in span]; o['SM_window_rung_med'] = sm
            law = LAW[(m['form'], m['M'], m['N'])]; o['law_1cta'] = law
            o['SMcy_4pt'] = round(lsq([2 * x for x in LAD], sm), 3); o['SMcy_3pt'] = round(lsq([2 * x for x in LAD[1:]], sm[1:]), 3); o['SMcy_2pt'] = round(lsq([2 * x for x in LAD[2:]], sm[2:]), 3)
            o['rep1_partner_idle_med'] = st.median(single[1])
            o['rep0_all_med'] = st.median(single[0]); o['rep0_lead_med'] = st.median([x for x in lead[0] if x is not None])
            L = np.array([x for x in lead[0]]); S = np.array(single[0])
            mk = np.abs(L) <= 20
            o['rep0_conc_n'] = int(mk.sum()); o['rep0_conc_med'] = float(np.median(S[mk])) if mk.any() else None
            o['rep0_conc_excess'] = (o['rep0_conc_med'] - o['rep1_partner_idle_med']) if mk.any() else None
            o['rep0_nonconc_med'] = float(np.median(S[np.abs(L) > 100])) if (np.abs(L) > 100).any() else None
            for r in (2, 3):
                lr = [x for x in lead[r] if x is not None]
                o[f'rep{r}_lead_med'] = st.median(lr) if lr else None
                o[f'rep{r}_single_med'] = st.median(single[r])
                pf = [s_ for s_, l_ in zip(single[r], lead[r]) if l_ is not None and l_ < 0]
                o[f'rep{r}_partner_first_n'] = len(pf); o[f'rep{r}_partner_first_single_med'] = st.median(pf) if pf else None
        cells.append(o)
json.dump(dict(doc=__doc__, cells=cells), open(sys.argv[1], 'w'), indent=1)
for o in cells:
    if o['grid'] == 296:
        print(f"{o['form']:7s} M{o['M']:3d} N{o['N']:3d} law {o['law_1cta']} SM 4/3/2pt {o['SMcy_4pt']}/{o['SMcy_3pt']}/{o['SMcy_2pt']} idle {o['rep1_partner_idle_med']} rep0 all {o['rep0_all_med']} lead_med {o['rep0_lead_med']} conc n={o['rep0_conc_n']} {o['rep0_conc_med']} (+{o['rep0_conc_excess']}) nonconc {o['rep0_nonconc_med']} | rep2 lead {o['rep2_lead_med']} single {o['rep2_single_med']} pf {o['rep2_partner_first_n']}/{o['rep2_partner_first_single_med']} | rep3 lead {o['rep3_lead_med']} single {o['rep3_single_med']} | bad {o['bad_total']} tmo {o['timeouts']} {o.get('m64_bad_vs_rank_changed_since_last_M128', '')}")
    else:
        print(f"1CTA {o['form']:7s} M{o['M']:3d} N{o['N']:3d} bad {o['bad_total']}")
