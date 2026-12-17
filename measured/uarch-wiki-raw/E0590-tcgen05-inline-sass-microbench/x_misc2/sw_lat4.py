"""item 1 (fixed probe): gen_lat3 multi-warp polling, artifact tc5x_misc2_7. Per cfg ND dither samples x 148 CTAs; quadrants 1-3."""
import sys, json, os, statistics; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sweep import *; from kinds import *
P = json.load(open('tc5x_misc2_7.patches.json'))['all']
cub, sha = get_patched_cubin('tc5x_misc2_7', 'lat4_h_ss', P['patch_id'], P['sha'])
SENT = 0x7fc0dead; ND = 64; DSTEP = 1; LIM = 64; G = int(os.environ.get('G', '148'))
def lrow(kind, M, N, probe, ts=False, ws=False):
    form, fills, meta, row = cell(kind, M, N, ts=ts, ws=ws)
    r = row[:11] + [ND, DSTEP, LIM, SENT, probe]
    meta = dict(meta); meta['probe'] = probe
    return form, fills, meta, r
cells = []
SSK = ['bf16', 's8', 'e4m3', 'mxf8', 'mxf4', 'nvf4']
for ts in (False, True):
    for kind in SSK:
        for N in (64, 256):
            for pr in sorted({0, N // 2, N - 1}): cells.append(lrow(kind, 128, N, pr, ts=ts))
    for N in (64, 256):
        for pr in sorted({0, N // 2, N - 1}): cells.append(lrow('bf16', 64, N, pr, ts=ts))
for pr in (16, 32, 64, 96, 160, 192, 224): cells.append(lrow('bf16', 128, 256, pr))
for ts in (False, True):
    for M in (32, 64):
        for N in (64, 256):
            nc = N * M // 128
            for pr in sorted({0, nc // 2, nc - 1}): cells.append(lrow('bf16', M, N, pr, ts=ts, ws=True))
    for pr in (0, 63): cells.append(lrow('bf16', 128, 64, pr, ts=ts, ws=True))


from collections import OrderedDict
groups = OrderedDict()
for form, fills, meta, r in cells: groups.setdefault((form, fills), []).append((meta, r))
items, metas = [], []
for (form, fills), cl in groups.items():
    for i in range(0, len(cl), 12):
        grp = cl[i:i + 12]
        flat = [w for _, r in grp for w in r]
        items.append(item(cub, 'lat4_' + form, flat, len(grp), list(fills), grid=G, timeout=20.0, res_words=16 * ND * len(grp) * G, dump_words=16))
        metas.append(grp)
print('items', len(items), 'cells', len(cells), file=sys.stderr)
per = max(1, min(40, int(30e6 // len(cub))))
M32 = 0xffffffff
def rel(a, b): return (a - b) & M32 if ((a - b) & M32) < 0x80000000 else -(((b - a) & M32))
out = []
for b0 in range(0, len(items), per):
    raw = run_batch(items[b0:b0 + per], label='lat4_%d' % b0)
    json.dump(raw, open(f'raw/raw_lat4_{b0}.json', 'w'))
    if 'results' not in raw:
        print('BATCH FAILED', json.dumps(raw)[:400], file=sys.stderr)
        for grp in metas[b0:b0 + per]:
            for meta, _ in grp: o = dict(meta); o['error'] = 'BATCH_FAILED'; out.append(o)
        continue
    for grp, res in zip(metas[b0:b0 + per], raw['results']):
        if not res.get('ok') or not res.get('outputs'):
            for meta, _ in grp: o = dict(meta); o['error'] = str(res.get('error'))[:200]; out.append(o)
            continue
        w = u32s(fetch(res['outputs'][1])); n = len(grp)
        for c, (meta, r) in enumerate(grp):
            o = dict(meta)
            q = {1: dict(L=-10**9, U=10**9, polls=[], first=[], lim=0), 2: dict(L=-10**9, U=10**9, polls=[], first=[], lim=0), 3: dict(L=-10**9, U=10**9, polls=[], first=[], lim=0)}
            tm, cw, ts0 = [], [], []
            for b in range(G):
                for d in range(ND):
                    k = 16 * (b * n * ND + c * ND + d); S = w[k:k + 16]
                    t0 = S[0]; tm.append(rel(S[1], t0)); cw.append(rel(S[2], t0)); ts0.append(rel(S[13], t0))
                    for wq in (1, 2, 3):
                        tp, tc, pl = S[4 + 3 * (wq - 1)], S[5 + 3 * (wq - 1)], S[6 + 3 * (wq - 1)]
                        Q = q[wq]; Q['polls'].append(pl)
                        if pl >= LIM: Q['lim'] += 1; continue
                        if pl >= 2: Q['L'] = max(Q['L'], rel(tp, t0))
                        else: Q['first'].append(rel(tc, t0))
                        Q['U'] = min(Q['U'], rel(tc, t0))
            o['quadrants'] = {wq: dict(L=Q['L'], U=Q['U'], width=Q['U'] - Q['L'], polls_hist=dict(sorted(__import__('collections').Counter(Q['polls']).items())),
                                     n_first_poll_changed=len(Q['first']), n_limit=Q['lim']) for wq, Q in q.items()}
            Ls = [Q['L'] for Q in q.values()]; Us = [Q['U'] for Q in q.values()]
            o.update(L=max(Ls), U=min(Us), tm=sorted(set(tm)), cw_med=statistics.median(cw), cw_rng=(min(cw), max(cw)),
                     poll_start_rng=(min(ts0), max(ts0)), gpu_uuid=(res.get('gpu') or {}).get('uuid'))
            out.append(o)
    json.dump(dict(cells=out, sha=sha, patch=P, ND=ND, DSTEP=DSTEP, LIM=LIM, G=G), open('res_lat4.json', 'w'), indent=1)
for o in out:
    if 'error' in o: print(o['form'], o['kind'], o['M'], o['N'], o['probe'], 'ERR', o['error'][:100]); continue
    qq = ' '.join(f"q{k}:({v['L']},{v['U']}]" for k, v in o['quadrants'].items())
    print(f"{o['form']:7s} {o['kind']:5s} M{o['M']:3d} N{o['N']:3d} c{o['probe']:3d} {qq} tm={o['tm']} cw={o['cw_med']} {o['cw_rng']} ps={o['poll_start_rng']}")
