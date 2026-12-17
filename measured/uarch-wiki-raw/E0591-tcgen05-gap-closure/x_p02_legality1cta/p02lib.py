"""p02lib: E0590 package p02_legality1cta -- 1-CTA (kind, N) legality + rate cells on tc5_mma_all patch 3 (cfg-only, no build).

Chained items: one KernelBox item = one timing kernel (form), several plan steps (one per kind fill set), cells ordered
known -> confident -> medium -> uncertain family -> ONE predicted-trap terminal cell. salvage.on_error reads the result
buffer after a 715, so every cell before a trap keeps its data; the first cell with no completed CTA is the trapping cell.
"""
import sys, json, struct, statistics, base64, zlib, os
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cfglib import *
from kinds import KINDS

GRID = 148
NALL = list(range(8, 257, 8))
BS = ('mxf8', 'mxf4', 'nvf4')
I8 = ('s8', 'u8')
NMMA = 1 + (2 + 4 + 8 + 16) * 16 * 3 + 4      # clear + ladder (3 reps) + 4 singles = 1445 (gen_mma.py)

# ---------------- a-priori laws (copied from gen/laws.py, E0589 sec 3.2) ----------------
def F(M): return {64: 23, 128: 39}[M]
def ts_dense(N, scaled):
    if scaled: return max(12, N / 2)
    return {8: 8, 16: 9}.get(N, N / 2)
def law_dense(M, N, ts, scaled):
    if ts: return ts_dense(N, scaled)
    return max(F(M), (M + N) / 4, N / 2)
def law_sparse(M, N, ts, scaled):
    if ts: return max(12, N / 2) if scaled else {8: 9, 16: 10}.get(N, N / 2)
    return max(F(M), M / 4 + N / 2)
def pred_legal(kind, M, N, sparse):
    """E0589 legality law extrapolated a priori (sec 2.4/3.3): cg1 non-ws M in {64,128} (block-scaled: 128 only),
    N multiple of 8 in [8,256]; kind::i8 additionally traps at N%16==8 with N>=40; sparse = same rule as dense."""
    if M == 32: return False
    if kind in BS and M != 128: return False
    if M not in (64, 128): return False
    if N % 8 or not 8 <= N <= 256: return False
    if kind in I8 and N % 16 == 8 and N >= 40: return False
    return True
def pred_cy(kind, M, N, ts, sparse):
    if not pred_legal(kind, M, N, sparse): return None
    sc = kind in BS
    return law_sparse(M, N, ts, sc) if sparse else law_dense(M, N, ts, sc)

FORMBASE = {'bf16': 'h', 'f16': 'h', 'tf32': 'h', 'e4m3': 'q', 'e5m2': 'q', 'e2m3': 'q', 'e3m2': 'q', 'e2m1': 'q',
            's8': 'i', 'u8': 'i', 'mxf8': 'qs', 'mxf4': 'o2', 'nvf4': 'o4'}

def mk(kind, M, N, ts=False, sparse=False, meta_rel=256, sfa_rel=256, expect_mul=1.0, cls='conf', part='', note=''):
    base, idf, fill, fsf, exp, isint, bs = KINDS[kind]
    form = base + ('_ts' if ts else '_ss')
    idesc = idf(M, N)
    if sparse: idesc |= (1 << 2)
    e = exp * expect_mul
    if isint: e = int(e)
    row = cfg(idesc, expect=e, expect_int=isint, check_col=N - 1, half_lanes=(M == 64), sfa_rel=sfa_rel,
              meta_rel=(meta_rel if sparse else 0xffffffff))
    pl = pred_legal(kind, M, N, sparse)
    m = dict(kind=kind, M=M, N=N, form=form, sparse=int(sparse), meta_rel=meta_rel if sparse else None, sfa_rel=sfa_rel,
             expect=e, expect_mul=expect_mul, cls=cls, part=part, note=note, pred_legal=pl,
             pred_cy=pred_cy(kind, M, N, ts, sparse))
    # predicted value-gate result (bad count summed over the grid): exact = 0; wrong expect = every live lane, 2 columns
    live = 64 if M == 64 else 128
    m['pred_bad'] = 0 if expect_mul == 1.0 else GRID * live * 2
    return dict(meta=m, row=row, fills=(fill, fill, fsf))

def check_idesc(c):
    """CPU validation of one cell's cfg row: idesc fields decode back to (M, N, sparse, formats)."""
    m, r = c['meta'], c['row']
    i = r[0]
    assert ((i >> 17) & 0x3f) << 3 == m['N'], (m, hex(i))
    assert ((i >> 24) & 0x1f) << 4 == m['M'], (m, hex(i))
    assert ((i >> 2) & 1) == m['sparse'], (m, hex(i))
    assert (i & 3) == 0
    if m['kind'] in BS:
        assert (i >> 23) & 1 == (0 if m['kind'] == 'nvf4' else 1)
    else:
        cf = (i >> 4) & 3; assert cf == (2 if m['kind'] in I8 else 1), m
    assert r[11] == (m['meta_rel'] if m['sparse'] else 0xffffffff)
    assert r[9] == m['sfa_rel']
    assert ((r[14] >> 16) & 0xff) == m['N'] - 1
    assert bool(r[14] & 4) == (m['M'] == 64)
    if m['kind'] in I8:
        assert r[12] == int(m['expect']) & 0xffffffff
    else:
        assert abs(struct.unpack('<f', struct.pack('<I', r[12]))[0] - m['expect']) < 1e-6
    return True

def build_item(cub, form, steps, timeout=2.5):
    """steps: list of (fills, [cells]) -- all cells of one item use kernel mma_<form>; one plan step per fill set."""
    cells = [c for _, cl in steps for c in cl]
    for c in cells: assert c['meta']['form'] == form, (form, c['meta'])
    ncell = len(cells)
    cfgw = [w for c in cells for w in c['row']]
    outs = [{'spec': 'uint32;n=%d' % len(cfgw), 'seed': seed_u32(cfgw), 'role': 'input', 'return': {'mode': 'none'}},
            {'spec': 'uint32;n=%d' % (64 * GRID * ncell), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}},
            {'spec': 'uint32;n=%d' % (256 * ncell), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}}]
    psteps, c0, layout = [], 0, []
    for fills, cl in steps:
        n = len(cl)
        params = [{'ptr': 'output', 'idx': 0, 'offset': 4 * 16 * c0}, {'scalar': 'uint32', 'value': n},
                  {'ptr': 'output', 'idx': 1, 'offset': 4 * 64 * GRID * c0}, {'ptr': 'output', 'idx': 2, 'offset': 4 * 256 * c0}] + \
                 [{'scalar': 'uint32', 'value': s & 0xffffffff} for s in fills]
        psteps.append({'kernel': 0, 'grid': [GRID, 1, 1], 'block': [128, 1, 1], 'smem': 98304, 'params': params, 'clear_outputs': False})
        layout.append(dict(c0=c0, n=n, fills=[f & 0xffffffff for f in fills]))
        c0 += n
    it = {'cubins': [cub], 'func_names': ['mma_' + form], 'n': 1, 'plan': {'steps': psteps}, 'outputs': outs,
          'eval_timeout_s': timeout, 'salvage': {'outputs': [1, 2], 'snapshots': 0, 'on_error': True}}
    return it, layout

def seed_u32(words):
    raw = struct.pack('<%dI' % len(words), *[w & 0xffffffff for w in words])
    return {'data_b64': base64.b64encode(zlib.compress(raw)).decode(), 'encoding': 'zlib+b64'}

# ---------------- decoding (incl. salvaged outputs after a trap) ----------------
def lsq(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs); sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx; a = my - b * mx
    return b, a, max(abs(y - (a + b * x)) for x, y in zip(xs, ys))

def f32(u): return struct.unpack('<f', struct.pack('<I', u & 0xffffffff))[0]

def cell_base(layout, ci):
    """(word offset of the cell's step block, local index, step cell count): the kernel writes R = res + 64*(b*n_step + c_local)
    from the step's own res pointer (offset 64*GRID*c0 words). Fix 2026-10-12: the first decode used item-wide indices."""
    for st in layout:
        if st['c0'] <= ci < st['c0'] + st['n']:
            return 64 * GRID * st['c0'], ci - st['c0'], st['n']
    raise IndexError(ci)

def decode_cell(words, ci, ncell, row, layout=None):
    """per-cell summary over the CTAs that COMPLETED the cell (every ladder/short done slot nonzero)."""
    base, ci, ncell = cell_base(layout, ci) if layout is not None else (0, ci, ncell)
    lad = [(row[13] >> (8 * p)) & 0xff for p in range(4)]
    nreps = (row[14] >> 8) & 0xff or 3
    per, ncomp, nchk = [], 0, 0
    for b in range(GRID):
        R = words[base + 64 * (b * ncell + ci): base + 64 * (b * ncell + ci) + 64]
        if len(R) < 64: continue
        pts = [(lad[p] * 16, [(R[2 * (p * 4 + r)], R[2 * (p * 4 + r) + 1]) for r in range(nreps)]) for p in range(4) if lad[p]]
        short = [(R[48 + 2 * r], R[49 + 2 * r]) for r in range(4)]
        started = any(R[:56])
        comp = all(d for _, reps in pts for _, d in reps) and all(d for _, d in short)
        checked = comp and (R[61] or R[62] or R[63])
        per.append(dict(b=b, pts=pts, short=short, started=started, comp=comp, checked=bool(checked), bad=R[60], v0=R[61], v1=R[62], smid=R[63]))
    comp = [p for p in per if p['comp']]
    o = dict(n_started=sum(p['started'] for p in per), n_complete=len(comp), n_checked=sum(p['checked'] for p in per))
    if not comp: return o
    slopes, issl, res, icpt, singles = [], [], [], [], []
    for p in comp:
        xs = [x for x, _ in p['pts']]
        done = [statistics.median([d for _, d in reps]) for _, reps in p['pts']]
        iss = [statistics.median([i for i, _ in reps]) for _, reps in p['pts']]
        s, a, r = lsq(xs, done); slopes.append(s); icpt.append(a); res.append(r); issl.append(lsq(xs, iss)[0])
        singles.append(min(d for _, d in p['short']))
    xs0 = [x for x, _ in comp[0]['pts']]
    o.update(ladder_mma=xs0,
             rung_done_med=[statistics.median(statistics.median([d for _, d in p['pts'][i][1]]) for p in comp) for i in range(len(xs0))],
             rung_issue_med=[statistics.median(statistics.median([s for s, _ in p['pts'][i][1]]) for p in comp) for i in range(len(xs0))],
             rung_done_cta0_reps=[[d for _, d in comp[0]['pts'][i][1]] for i in range(len(xs0))],
             cy=statistics.median(slopes), cy_min=min(slopes), cy_max=max(slopes), issue_cy=statistics.median(issl),
             icpt=statistics.median(icpt), resid=max(res), single_done=statistics.median(singles), single_min=min(singles),
             smids_distinct=len(set(p['smid'] for p in comp if p['checked'])))
    chk = [p for p in comp if p['checked']]
    if chk:
        isint = row[14] & 1
        o['bad'] = sum(p['bad'] for p in chk)
        o['v0_raw'] = chk[0]['v0']; o['v1_raw'] = chk[0]['v1']
        o['v0'] = chk[0]['v0'] if isint else f32(chk[0]['v0'])
        o['v1'] = chk[0]['v1'] if isint else f32(chk[0]['v1'])
        o['v0_distinct'] = len(set(p['v0'] for p in chk))
    return o
