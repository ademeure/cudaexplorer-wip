"""sweep: run cfg cells of one harness kernel on B200 (or B300) and summarise."""
import sys, json, statistics, struct, time
sys.path.insert(0, '../../mcp'); sys.path.insert(0, '.')
from kbrun import *
from cfglib import *

def lsq(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs); sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx; a = my - b * mx
    res = max(abs(y - (a + b * x)) for x, y in zip(xs, ys))
    return b, a, res

def summarise(cells, rows, D, nctas):
    out = []
    for c, (meta, row) in enumerate(zip(cells, rows)):
        per = D[c]
        slopes, issl, icpt, resid, short1, bads, vals = [], [], [], [], [], [], set()
        for b in range(nctas):
            p = per[b]
            xs = [pt[0] for pt in p['points']]
            done = [statistics.median([r[1] for r in pt[1]]) for pt in p['points']]
            iss = [statistics.median([r[0] for r in pt[1]]) for pt in p['points']]
            s, a, r = lsq(xs, done); slopes.append(s); icpt.append(a); resid.append(r)
            issl.append(lsq(xs, iss)[0])
            if p['short'][0][1]: short1.append(min(x[1] for x in p['short']))
            bads.append(p['bad']); vals.add(p['v0'])
        o = dict(meta)
        # per-rung data (rule 4a): ladder x (CTA-median of the rep-median elapsed), done and issue
        xs0 = [pt[0] for pt in per[0]['points']]
        o['ladder_mma'] = xs0
        o['rung_done_med'] = [statistics.median(statistics.median([r[1] for r in per[b]['points'][i][1]]) for b in range(nctas)) for i in range(len(xs0))]
        o['rung_issue_med'] = [statistics.median(statistics.median([r[0] for r in per[b]['points'][i][1]]) for b in range(nctas)) for i in range(len(xs0))]
        o['rung_done_cta0_reps'] = [[r[1] for r in per[0]['points'][i][1]] for i in range(len(xs0))]
        o.update(cy=statistics.median(slopes), cy_min=min(slopes), cy_max=max(slopes), issue_cy=statistics.median(issl),
                 icpt=statistics.median(icpt), resid=max(resid), single_done=statistics.median(short1) if short1 else None,
                 single_min=min(short1) if short1 else None, bad=sum(bads), nctas=nctas,
                 v0=struct.unpack('<f', struct.pack('<I', per[0]['v0']))[0])
        out.append(o)
    return out

def run_cells(cub, func, cells, fills, grid=148, chunk=16, label='sweep', gpu_type='B200', timeout=20.0, isolate=False):
    """cells: list of (meta dict, cfg row). Returns summaries (one per cell) + raw."""
    items, groups = [], []
    step = 1 if isolate else chunk
    for i in range(0, len(cells), step):
        grp = cells[i:i + step]
        rows = [r for _, r in grp]
        flat = [w for r in rows for w in r]
        items.append(item(cub, func, flat, len(rows), fills, grid=grid, timeout=timeout))
        groups.append(grp)
    raw = run_batch(items, gpu_type=gpu_type, label=label)
    summ = []
    for grp, res in zip(groups, raw.get('results', [])):
        rows = [r for _, r in grp]
        if not res.get('ok') or not res.get('outputs'):
            for meta, _ in grp:
                o = dict(meta); o['error'] = str(res.get('error'))[:160]; summ.append(o)
            continue
        w = u32s(fetch(res['outputs'][1]))
        D = decode_res(w, len(rows), grid, rows)
        s = summarise([m for m, _ in grp], rows, D, grid)
        for o in s: o['gpu'] = (res.get('gpu') or {}).get('device_name')
        summ += s
    return summ, raw

def show(summ, keys=('kind', 'M', 'N')):
    for o in summ:
        k = ' '.join('%s=%s' % (x, o.get(x)) for x in keys)
        if 'error' in o: print(k, 'ERROR', o['error']); continue
        print(f"{k:28s} cy/MMA {o['cy']:8.3f} [{o['cy_min']:.3f},{o['cy_max']:.3f}] issue {o['issue_cy']:7.3f} "
              f"icpt {o['icpt']:7.1f} res {o['resid']:5.1f} single {o['single_done']} bad {o['bad']} v0 {o['v0']}")
