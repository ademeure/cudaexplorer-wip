"""sh1.py: (3) UTCSHIFT.DOWN semantics + latency/throughput (artifact tc5x_utccp_1, kernels sh_sem / sh_semc).
TMEM is prefilled with 0xC0000000 | lane<<16 | col (cols 0..511); after n shifts at taddr the 128 x 512 dump is decoded
to (source lane, source col) per cell. sh_semc adds a trailing UTCCP.4dp256bit (to cols 504..511) before the commit.
Saves raw_sh1.json, res_sh1.json."""
import sys, json, base64, zlib, statistics
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, '.')
import numpy as np
from kbrun import *
from cfglib import sdesc
from sweep import lsq
ART = 'tc5x_utccp_1'
P = json.load(open(ART + '.patches.json'))['all']
cub = base64.b64encode(open('sh_patched.cubin', 'rb').read()).decode()   # shpatch.py output (placeholder UTCCP -> UTCSHIFT.DOWN)
NW = 24 * 1024
img = np.array([0xA0000000 | i for i in range(NW)], dtype='<u4')
lo, hi = sdesc(128, 256)
LAD = (1, 2, 4, 8)

def row(dst, n, ladder=0):
    lad = sum(x << (8 * i) for i, x in enumerate(LAD)) if ladder else 0
    return [dst, n, lad, 3, 0, 0, lo, hi] + [0] * 8

def item(func, rows, grid=1, timeout=6.0):
    flat = [w for r in rows for w in r]; n = len(rows)
    outs = [{'spec': 'uint32;n=%d' % len(flat), 'seed': seed_u32(flat), 'role': 'input', 'return': {'mode': 'none'}},
            {'spec': 'uint32;n=%d' % (64 * n * grid), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}},
            {'spec': 'uint32;n=%d' % (128 * 512 * n), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}},
            {'spec': 'uint32;n=%d' % NW, 'seed': {'data_b64': base64.b64encode(zlib.compress(img.tobytes())).decode(), 'encoding': 'zlib+b64'},
             'role': 'input', 'return': {'mode': 'none'}}]
    params = [{'ptr': 'output', 'idx': 0}, {'scalar': 'uint32', 'value': n}, {'ptr': 'output', 'idx': 1},
              {'ptr': 'output', 'idx': 2}, {'ptr': 'output', 'idx': 3}]
    return {'cubins': [cub], 'func_names': [func], 'n': 1,
            'plan': {'steps': [{'kernel': 0, 'grid': [grid, 1, 1], 'block': [128, 1, 1], 'smem': 98304, 'params': params,
                                'clear_outputs': False}]}, 'outputs': outs, 'eval_timeout_s': timeout}

SEM = [(0, 1), (0, 2), (0, 3), (8, 1), (256, 1), (504, 1), (4, 1), (1, 1), (32 << 16, 1), (64 << 16, 1), (1 << 16, 1), (0, 127), (0, 128)]

def decode(D):
    """D [128][512] -> per cell (src lane, src col) or None for non-pattern values."""
    m = (D & 0xF0000000) == 0xC0000000
    sl = np.where(m, (D >> 16) & 0xfff, -1).astype(int); sc = np.where(m, D & 0xffff, -1).astype(int)
    return m, sl, sc

if __name__ == '__main__':
    items, keys = [], []
    for func in ('sh_sem', 'sh_semc'):
        # one cell per item so a trap/hang only loses that cell
        for dst, n in SEM:
            items.append(item(func, [row(dst, n)])); keys.append(('sem', func, dst, n))
        for dst in (0, 256):
            items.append(item(func, [row(dst, 1, ladder=1)], grid=148, timeout=20.0)); keys.append(('time', func, dst, 1))
    from xrun import run_split
    raw = run_split(items, label='sh1')
    json.dump(dict(keys=keys, raw=raw), open('raw_sh1.json', 'w'))
    out = []
    for (kind, func, dst, n), res in zip(keys, raw.get('results', [])):
        o = dict(kind=kind, func=func, dst=hex(dst), dst_lane=dst >> 16, dst_col=dst & 0xffff, n=n)
        if not res.get('ok') or not res.get('outputs'):
            o['error'] = str(res.get('error'))[:400]; o['error_envelope'] = str(res.get('error_envelope'))[:400]
            out.append(o); print(json.dumps(o)[:500]); continue
        R = u32s(fetch(res['outputs'][1])); D = np.array(u32s(fetch(res['outputs'][2])), dtype=np.uint32).reshape(128, 512)
        m, sl, sc = decode(D)
        L = np.arange(128)[:, None]; Cc = np.arange(512)[None, :]
        same = m & (sl == L) & (sc == Cc)
        changed = ~same
        o['single_issue'] = R[56]; o['single_done'] = R[57]
        o['n_changed'] = int(changed.sum())
        if changed.any():
            cl = np.where(changed.any(axis=1))[0]; cc = np.where(changed.any(axis=0))[0]
            o['changed_lanes'] = [int(cl.min()), int(cl.max()), len(cl)]; o['changed_cols'] = [int(cc.min()), int(cc.max()), len(cc)]
            # lane displacement of changed cells (src lane - dst lane), col displacement
            dl = (sl - L)[changed & m]; dc = (sc - Cc)[changed & m]
            o['lane_disp'] = {str(int(a)): int(b) for a, b in zip(*np.unique(dl, return_counts=True))}
            o['col_disp'] = {str(int(a)): int(b) for a, b in zip(*np.unique(dc, return_counts=True))}
            o['non_pattern'] = int((changed & ~m).sum())
            o['non_pattern_vals'] = [hex(int(x)) for x in np.unique(D[changed & ~m])[:6]]
            # rows 0..3 of the changed column band
            c0 = int(cc.min())
            o['col%d_lanes0_4_src' % c0] = [[int(sl[l, c0]), int(sc[l, c0])] for l in range(4)]
            o['col%d_lanes124_128_src' % c0] = [[int(sl[l, c0]), int(sc[l, c0])] for l in range(124, 128)]
            for qb in (31, 32, 33, 63, 64, 95, 96):
                o['col%d_lane%d_src' % (c0, qb)] = [int(sl[qb, c0]), int(sc[qb, c0])]
        if kind == 'time':
            xs = [8 * x for x in LAD]; rung, rung_iss, slopes = [], [], []
            per = []
            for b in range(148):
                Rb = R[64 * b: 64 * b + 64]
                ys = [statistics.median([Rb[2 * (p * 4 + r) + 1] for r in range(3)]) for p in range(4)]
                iss = [statistics.median([Rb[2 * (p * 4 + r)] for r in range(3)]) for p in range(4)]
                per.append((ys, iss, Rb[57])); slopes.append(lsq(xs, ys)[0])
            rung = [statistics.median(p[0][i] for p in per) for i in range(4)]
            rung_iss = [statistics.median(p[1][i] for p in per) for i in range(4)]
            s, a, r = lsq(xs, rung)
            o.update(ladder_shifts=xs, rung_done_med=rung, rung_issue_med=rung_iss, cy_per_shift=s, icpt=a, resid=r,
                     cy_cta_min=min(slopes), cy_cta_max=max(slopes), issue_cy=lsq(xs, rung_iss)[0],
                     single_done_med=statistics.median(p[2] for p in per), rung_done_cta0_reps=[[R[2 * (p * 4 + rr) + 1] for rr in range(3)] for p in range(4)])
        out.append(o); print(json.dumps(o)[:700])
    json.dump(out, open('res_sh1.json', 'w'), indent=1)
