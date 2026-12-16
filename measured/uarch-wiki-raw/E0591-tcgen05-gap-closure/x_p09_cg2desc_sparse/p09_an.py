# p09_an.py: analyse raw/p09_<tag>.json against plan.pkl -> p09_result.json (per-cell scores, rivals, traps).
import sys, pickle, json, math
sys.path.insert(0, '<scratch>/tc5/x_p09_cg2desc_sparse')
from p09lib import *
import kbrun
from collections import Counter
PLAN = {p['id']: p for p in pickle.load(open(HERE + '/plan.pkl', 'rb'))}
tags = sys.argv[1].split(',') if len(sys.argv) > 1 else ['batch1']
RES = {}
for tg in tags:
    r = json.load(open(f'{HERE}/raw/p09_{tg}.json'))
    for pid, x in zip(r['_item_ids'], r.get('results', []) or []):
        if pid in RES and RES[pid][0] == 'ok': continue
        RES[pid] = (tg, x)
def two(func): return func.startswith('cg2s') or func.startswith('sem2c')
out = []
def tag_loc(M, N, m, n, dcol):
    if M == 256: return m // 128, m % 128, n + dcol
    return m // 64, 64 * (n // (N // 2)) + m % 64, n % (N // 2) + dcol
for pid, p in PLAN.items():
    if pid not in RES:
        for c in p['cells']: out.append(dict(item=pid, cell=c['name'], status='NOT RUN'))
        continue
    tg, x = RES[pid]
    if not x.get('ok') or not x.get('outputs'):
        err = (str(x.get('error')) + ' | ' + str(x.get('error_envelope'))[:500])[:900]
        for c in p['cells']: out.append(dict(item=pid, batch=tg, cell=c['name'], status='ERR', err=err))
        continue
    nc = len(p['cfgs'])
    Dall = np.array(kbrun.u32s(kbrun.fetch(x['outputs'][1])), dtype=np.uint32)
    Dall = Dall.reshape(nc, 2, 128, 256) if two(p['func']) else Dall.reshape(nc, 1, 128, 256)
    T = kbrun.u32s(kbrun.fetch(x['outputs'][2]))
    for ci, c in enumerate(p['cells']):
        D = Dall[ci]; rec = dict(item=pid, batch=tg, cell=c['name'], status='ok', func=p['func'])
        cf = p['cfgs'][ci]
        c0d, ncd = ((cf[13] >> 16), cf[13] & 0xffff) if p['func'].startswith('cg2s') else (0, cf[13])
        dumped = np.zeros(D.shape, dtype=bool); dumped[:, :, c0d:c0d + ncd] = True     # only dumped columns are observable
        written = int(((D != SENT) & dumped).sum()); rec['dumped_cols'] = [int(c0d), int(c0d + ncd)]
        if c['kind'] in ('tag', 'tstag'):
            M, N = c['M'], c['N']; dcol = c['d_rel'] & 0xffff
            obs = np.zeros((M, N), dtype=np.int64); foot = np.zeros(D.shape, dtype=bool)
            for m in range(M):
                for n in range(N):
                    rk, ln, cl = tag_loc(M, N, m, n, dcol)
                    obs[m, n] = dec_tag(D[rk, ln, cl]); foot[rk, ln, cl] = True
            rec.update(cells=M * N, match=int((obs == c['exp']).sum()), rivals={k: int((v == obs).sum()) for k, v in c['rivals'].items()},
                       nontag=int((obs < 0).sum()), stray_outside_footprint=int(((D != SENT) & ~foot & dumped).sum()), written=written)
            bad = np.argwhere(obs != c['exp'])
            rec['first_bad'] = [(int(i), int(j), int(obs[i, j]), int(c['exp'][i, j])) for i, j in bad[:6]]
            if c['kind'] == 'tstag' and M == 128:
                d = obs[obs >= 0]
                rec['A_lane_seen_minus_m%64'] = dict(Counter(int(((v // 128) % 128) - 0) for v in []))
                lanes = Counter()
                for m in range(M):
                    for n in range(0, N, 8):
                        v = obs[m, n]
                        if v >= 0: lanes[(int(v // (128 * 128)), int((v // 128) % 128) - m % 64, 'n<N/2' if n < N // 2 else 'n>=N/2')] += 1
                rec['A_src_(rank, lane-m%64, half)'] = {str(k): v for k, v in sorted(lanes.items())}
            if rec['stray_outside_footprint']:
                # where did writes land? per rank x lane-block x 32-col block
                wl = Counter()
                for rk in range(D.shape[0]):
                    for lb in range(4):
                        for cb in range(8):
                            v = int((D[rk, 32 * lb:32 * lb + 32, 32 * cb:32 * cb + 32] != SENT).sum())
                            if v: wl[f'r{rk} lanes{32 * lb}-{32 * lb + 31} cols{32 * cb}-{32 * cb + 31}'] = v
                rec['written_blocks'] = dict(wl)
        elif c['kind'] in ('sp2', 'dense2', 'sp1', 'dense1', 'ws'):
            M, N = c['M'], c['N']; got = np.full((M, N), np.nan); foot = np.zeros(D.shape, dtype=bool)
            V = Dval(D, c['isint'])
            for m in range(M):
                for n in range(N):
                    if c['kind'] == 'ws':
                        C = c['C']; rk, ln, cl = 0, m + M * (n // C), n % C
                    else:
                        rk, ln = c['dmap'][m]; cl = n
                    got[m, n] = V[rk, ln, cl]; foot[rk, ln, cl] = True
            ref = c['ref']
            rec.update(cells=M * N, mismatches=int((got != ref).sum()), rivals={k: (None if v is None else int((v == got).sum())) for k, v in c['rivals'].items()},
                       stray_outside_footprint=int(((D != SENT) & ~foot & dumped).sum()), sentinel_in_footprint=int(((D == SENT) & foot).sum()))
            if 'bit' in c: rec['idesc_bit'] = c['bit']
            bad = np.argwhere(got != ref)
            rec['first_bad'] = [(int(i), int(j), float(got[i, j]), float(ref[i, j])) for i, j in bad[:5]]
            if rec['mismatches']:
                rows = sorted({int(i) for i, j in bad}); rec['bad_rows_n'] = len(rows); rec['bad_rows_head'] = rows[:12]
                rec['got_eq_2ref'] = int((got == 2 * ref).sum())
        elif c['kind'] == 'sfmap':
            M, N = c['M'], c['N']; w = c['which']; F = D.view(np.float32).astype(np.float64)
            seen = {}; nonpow = 0
            for m in range(M):
                for n in range(N):
                    rk, ln, cl = tag_loc(M, N, m, n, 0)
                    v = F[rk, ln, cl]
                    if not (v > 0) or not math.isfinite(v): nonpow += 1; continue
                    e = math.log2(v / 32.0)
                    if abs(e - round(e)) > 1e-9: nonpow += 1; continue
                    seen[(m, n)] = int(round(e)) + 127
            rows = M // 2; models = {}
            for (m, n), code in seen.items():
                r_, ml = m // rows, m % rows
                if w == 'SA1':
                    rs, col = (code - 100) // 64, (code - 100) % 64 - (c['sfa'] - 384)
                    models.setdefault('rank=m//(M/2), col=sfa+ml//32 (1-CTA law, local row)', []).append(rs == r_ and col == ml // 32)
                    models.setdefault('col=sfa+m//32 (global row)', []).append(col == m // 32)
                    models.setdefault('col offset ignored: col=ml//32 + (sfa-384)', []).append(col + (c['sfa'] - 384) == ml // 32)
                elif w == 'SA2':
                    lane = code - 60
                    models.setdefault('lane=ml (1-CTA law, local row)', []).append(lane == ml)
                    models.setdefault('lane=D lane of (m,n)', []).append(lane == tag_loc(M, N, m, n, 0)[1])
                elif w == 'SB1':
                    rs, col = (code - 100) // 64, (code - 100) % 64 - (c['sfb'] - 448)
                    models.setdefault('rank=rank of D row, col=sfb+n//32', []).append(rs == r_ and col == n // 32)
                    models.setdefault('rank=n//(N/2) (B-half owner), col=sfb+n//32', []).append(rs == n // (N // 2) and col == n // 32)
                    models.setdefault('rank=rank of D row, col=sfb+(n%(N/2))//32', []).append(rs == r_ and col == (n % (N // 2)) // 32)
                elif w == 'SB2':
                    lane = code - 60
                    models.setdefault('lane=32*(ml//32)+n%32 (1-CTA law, local row)', []).append(lane == 32 * (ml // 32) + n % 32)
                    models.setdefault('lane=32*(Dlane//32)+n%32', []).append(lane == 32 * (tag_loc(M, N, m, n, 0)[1] // 32) + n % 32)
            rec.update(cells=M * N, decoded=len(seen), nonpow=nonpow, models={k: f'{sum(v)}/{len(v)}' for k, v in models.items()})
            # compact sample of decoded codes
            rec['sample'] = {f'{m},{n}': seen.get((m, n)) for m, n in [(0, 0), (1, 0), (31, 0), (32, 0), (63, 0), (64, 0), (127, 0), (128, 0), (255, 0), (0, 31), (0, 32), (0, 63)] if m < M}
        rec['t'] = T[(3 * (2 if two(p['func']) else 1)) * ci:(3 * (2 if two(p['func']) else 1)) * (ci + 1)]
        out.append(rec)
json.dump(out, open(f'{HERE}/p09_result.json', 'w'), indent=1, default=str)
for o in out:
    s = {k: v for k, v in o.items() if k not in ('first_bad', 't', 'sample', 'written_blocks', 'func', 'batch')}
    print(json.dumps(s, default=str)[:600])
