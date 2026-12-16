"""re-analysis of raw/raw_lat4_*.json per sample: frame = t0 (CS2R before MMA) restricted to samples with tm-t0 == 2 (undelayed MMA
issue; patched stalls CS2R S1 + MMA S1, dis/tc5x_misc2_7_dis.json), and frame = tm for all samples. Rebuilds the cell order of sw_lat4.py."""
import json, os, sys, glob, statistics, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kinds import *
sys.path.insert(0, '<scratch>/mcp')
from kbrun import fetch, u32s
SENT = 0x7fc0dead; ND = 64; DSTEP = 1; LIM = 64; G = 74
src = open('sw_lat4.py').read()
a = src.index('def lrow('); b = src.index('items, metas = [], []')
exec(src[a:b])          # rebuilds `cells` and `groups` exactly as sw_lat4 did
metas = []
for (form, fills), cl in groups.items():
    for i in range(0, len(cl), 12): metas.append(cl[i:i + 12])
raws = sorted(glob.glob('raw/raw_lat4_*.json'), key=lambda f: int(f.split('_')[-1].split('.')[0]))
results = []
for f in raws: results += json.load(open(f))['results']
assert len(results) == len(metas), (len(results), len(metas))
def rel(x, y):
    d = (x - y) & 0xffffffff
    return d if d < 0x80000000 else d - (1 << 32)
out = []
for grp, res in zip(metas, results):
    w = u32s(fetch(res['outputs'][1])); n = len(grp)
    for c, (meta, r) in enumerate(grp):
        Lt = -10**9; Ut = 10**9; Lm = -10**9; Um = 10**9; ntm = collections.Counter(); nclean = 0
        for bb in range(G):
            for d in range(ND):
                k = 16 * (bb * n * ND + c * ND + d); S = w[k:k + 16]
                t0, tm = S[0], S[1]; dtm = rel(tm, t0); ntm[dtm] += 1
                for wq in (1, 2, 3):
                    tp, tc, pl = S[4 + 3 * (wq - 1)], S[5 + 3 * (wq - 1)], S[6 + 3 * (wq - 1)]
                    if pl >= LIM: continue
                    if dtm == 2:
                        nclean += 1
                        if pl >= 2: Lt = max(Lt, rel(tp, t0))
                        Ut = min(Ut, rel(tc, t0))
                    if pl >= 2: Lm = max(Lm, rel(tp, tm))
                    Um = min(Um, rel(tc, tm))
        out.append(dict(form=meta['form'], kind=meta['kind'], M=meta['M'], N=meta['N'], col=meta['probe'],
                        t0frame_clean=(Lt, Ut), width_t0=Ut - Lt, tmframe=(Lm, Um), width_tm=Um - Lm, tm_hist=dict(ntm), n_clean_quadrant_samples=nclean))
groups2 = collections.OrderedDict()
for o in out: groups2.setdefault((o['form'], o['kind'], o['M'], o['N']), []).append(o)
laws = []
for k, rs in groups2.items():
    feas = []
    for bi in range(0, 2001):
        bsl = bi / 1000
        lo = max(r['t0frame_clean'][0] - bsl * r['col'] for r in rs); hi = min(r['t0frame_clean'][1] - bsl * r['col'] for r in rs)
        if lo < hi: feas.append((bsl, lo, hi))
    laws.append(dict(key=k, cols=[r['col'] for r in rs], t0frame=[r['t0frame_clean'] for r in rs], tmframe=[r['tmframe'] for r in rs],
                     b_range=(feas[0][0], feas[-1][0]) if feas else None,
                     a_at_b05=next(((round(lo, 2), round(hi, 2)) for bsl, lo, hi in feas if abs(bsl - 0.5) < 1e-9), None)))
json.dump(dict(note='frame t0 = CS2R immediately before the MMA (MMA issues 1 cy later, stalls S1/S1), samples with tm-t0==2 only; V = LDTM-issue time of the first changed read, true TMEM write <= V + LDTM issue->sample offset',
               cells=out, laws=laws), open('an_lat4b.json', 'w'), indent=1)
for l in laws: print(l['key'], l['cols'], l['t0frame'], 'b', l['b_range'], 'a(b=.5)', l['a_at_b05'])
bad = [o for o in out if o['width_t0'] <= 0]
print('inconsistent (clean frame):', [(o['form'], o['M'], o['N'], o['col'], o['t0frame_clean']) for o in bad])
print('tm hist example', out[0]['tm_hist'], out[50]['tm_hist'])
