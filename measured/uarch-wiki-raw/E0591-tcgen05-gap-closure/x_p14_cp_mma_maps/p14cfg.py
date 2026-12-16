"""p14cfg.py: cfg rows, expected values and run items for package p14 (artifact tc5x_p14_cp_mma_maps_1). CPU-only module."""
import sys, struct
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, '.')
from cfglib import sdesc, f32bits
from kinds import cell
from kbrun import seed_u32
import gen_mv
ART = 'tc5x_p14_cp_mma_maps_1'
GRID = 32
ONE_BF16, TWO_BF16 = 0x3f803f80, 0x40004000
CPCY = {'c256': 64, 'c32x4': 8}
TCY = {'h_ts': {8: 8, 16: 9, 32: 16, 64: 32, 128: 64, 256: 128}, 'h_ss': {8: 39, 64: 48}}
NS = {'h_ts': [8, 32, 64, 256], 'h_ss': [8, 64]}
HN = [8, 16, 32, 64, 128, 256]
A_BUFS = [384, 392, 400, 408]
CP_DST = 256

def row(form, N, mode, mi=0, ci=0, kc=0, mm=0, hiters=0, nreps=3, cp_src=1024, wrong_expect=False):
    f, fills, meta, r = cell('bf16', 128, N, ts=(form == 'h_ts'))
    assert f == form, (f, form)
    if wrong_expect: r[12] = f32bits(17.0)
    lo, hi = sdesc(128, 256)
    ext = [mode, mi, ci, kc, mm, lo, hi, cp_src, CP_DST, A_BUFS[1], A_BUFS[2], A_BUFS[3], hiters, nreps, 0, 0]
    out = r + ext
    assert len(out) == 32 and all(0 <= x < 2 ** 32 for x in out) and r[8] == A_BUFS[0]
    assert max(mi, ci, kc, mm, hiters) <= 255 and nreps <= 4
    return out, dict(form=form, N=N, mode=mode, mi=mi, ci=ci, kc=kc, mm=mm, hiters=hiters, nreps=nreps, wrong_expect=wrong_expect)

def nmma(m):
    per = {0: m['mi'] * 16, 2: m['mi'] * 16, 3: m['mm'], 5: m['hiters'] * 4, 6: m['hiters'] * 4, 7: m['hiters'] * 4, 8: m['hiters'] * 4}.get(m['mode'], 0)
    return 1 + m['nreps'] * per

def cm_rows(form, cps):
    """modes 0/1/2 (rungs r = 1,2,4 of a common target duration) and mode 3 (kc x mm grid) for every N; + 1 negative-control row."""
    rows = []
    for N in NS[form]:
        Tm, Tc = 16 * TCY[form][N], 8 * CPCY[cps]
        for rg in (1, 2, 4):
            dur = rg * max(Tm, Tc)
            mi, ci = max(1, round(dur / Tm)), max(1, round(dur / Tc))
            for mode in (0, 1, 2): rows.append(row(form, N, mode, mi=mi, ci=ci))
        for kc in (0, 1, 4):
            for mm in (0, 1, 16): rows.append(row(form, N, 3, kc=kc, mm=mm))
    rows.append(row(form, NS[form][0], 0, mi=1, ci=1, wrong_expect=True))
    return rows

def handoff_rows():
    rows = []
    for N in HN:
        for mode in (5, 6, 7, 8, 9):
            for hi in (2, 4, 8): rows.append(row('h_ts', N, mode, hiters=hi, cp_src=48 * 1024 + 1024))
    return rows

def handoff_expect(metas):
    """A buffers prefilled with fill_a = bf16 2.0 (TMEM 384..511); copies bring fill_b = 1.0 from smem 48K+1024; B = 1.0, K = 16:
    an MMA adds 32 if its A buffer still holds the prefill, 16 once a copy has landed there (UTCCP -> TS-A ordered, E0589 §5.11).
    TMEM persists across rows of one launch. Returns per-row expected D (every lane, col 0 and N-1)."""
    copied = [False] * 4; out = []
    for m in metas:
        val = lambda b: 16.0 if copied[b] else 32.0
        d = val(0)                      # clear MMA (!UPT) reads buffer 0
        for _ in range(m['nreps']):
            for _ in range(m['hiters']):
                for s in range(4):
                    if m['mode'] != 8: copied[(s + 1) % 4] = True
                    if m['mode'] != 9: d += val(s)
        out.append(d)
    return out

def cm_item(cub, steps, timeout=10.0, salvage=False):
    """steps: list of (kernel, rows, fill_a, fill_b). One output triple (cfg in, res, dump) per step."""
    outs, plan = [], []
    for s, (k, rows, fa, fb) in enumerate(steps):
        words = [w for r, _ in rows for w in r]
        n = len(rows)
        outs += [{'spec': 'uint32;n=%d' % len(words), 'seed': seed_u32(words), 'role': 'input', 'return': {'mode': 'none'}},
                 {'spec': 'uint32;n=%d' % (64 * GRID * n), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}},
                 {'spec': 'uint32;n=%d' % (256 * n), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}}]
        params = [{'ptr': 'output', 'idx': 3 * s}, {'scalar': 'uint32', 'value': n}, {'ptr': 'output', 'idx': 3 * s + 1},
                  {'ptr': 'output', 'idx': 3 * s + 2}, {'scalar': 'uint32', 'value': fa}, {'scalar': 'uint32', 'value': fb},
                  {'scalar': 'uint32', 'value': 0}]
        plan.append({'kernel': s, 'grid': [GRID, 1, 1], 'block': [128, 1, 1], 'smem': 98304, 'params': params, 'clear_outputs': False})
    it = {'cubins': [cub] * len(steps), 'func_names': [k for k, _, _, _ in steps], 'n': 1, 'plan': {'steps': plan}, 'outputs': outs, 'eval_timeout_s': timeout}
    if salvage: it['salvage'] = {'outputs': [3 * s + 1 for s in range(len(steps))], 'snapshots': 1, 'interval_s': 0.2}
    return it

def mv_item(cub, cells, timeout=10.0):
    """cells: list of (variant, mode, rel). One launch per cell (slot s); one shared out buffer, one prm input per cell."""
    funcs = sorted({'mv_' + v for v, _, _ in cells})
    prms = []
    for v, mode, rel in cells: prms += [0] * 32 + [mode, rel] + [0] * 30
    outs = [{'spec': 'uint32;n=%d' % (gen_mv.STRIDE * len(cells)), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}},
            {'spec': 'uint32;n=%d' % len(prms), 'seed': seed_u32(prms), 'role': 'input', 'return': {'mode': 'none'}}]
    plan = []
    for s, (v, mode, rel) in enumerate(cells):
        plan.append({'kernel': funcs.index('mv_' + v), 'grid': [1, 1, 1], 'block': [128, 1, 1], 'smem': 65536,
                     'params': [{'ptr': 'output', 'idx': 0}, {'ptr': 'output', 'idx': 1, 'offset': 256 * s}, {'scalar': 'uint32', 'value': s}],
                     'clear_outputs': False})
    return {'cubins': [cub] * len(funcs), 'func_names': funcs, 'n': 1, 'plan': {'steps': plan}, 'outputs': outs, 'eval_timeout_s': timeout}

MAP_CELLS = [(v, 3, 0) for v in gen_mv.MV if v.split('_')[1] not in ('x1', 'x2')]           # .x4 .. .x128, LD then ST, rel 0
REF_CELLS = ([(v, 3, 0) for v in ('d64_x2', 'd128_x2', 'd256_x2', 'd64_x1_pk', 'd128_x1_pk', 'd256_x1_pk', 'd256_x1', 't0_x1', 't16_x1', 's32_x1', 's32_x2')]
             + [('s32_x1_i0x100', 3, 16), ('s32_x2', 3, 510), ('s32_x1', 3, 511)]
             + [(v, 3, 2) for v in ('d64_x2', 'd128_x2', 'd256_x2', 'd256_x1_pk')]
             + [(v, 3, 0x100000) for v in ('d256_x1', 't0_x1', 't16_x1')])
PROBES_ALL = ([(v, m, 0x80000) for v in ('d256_x1', 't0_x1', 't16_x1') for m in (1, 2)]
              + [(v, m, 1) for v in ('d64_x2', 'd128_x2', 'd256_x2', 'd64_x1_pk', 'd128_x1_pk', 'd256_x1_pk') for m in (1, 2)])
# GPU budget (60 s, ~3 s per trapping item): LD-only probes, 8 of the 18; the rest stay NOT-EVALUATED
PROBES = [(v, 1, 1) for v in ('d64_x2', 'd128_x2', 'd256_x2', 'd256_x1_pk', 'd64_x1_pk')] + [(v, 1, 0x80000) for v in ('t0_x1', 't16_x1', 'd256_x1')]

PROBES2 = [(v, 2, 0x80000) for v in ('t0_x1', 't16_x1', 'd256_x1')] + [(v, 2, 1) for v in ('d64_x2', 'd256_x2')] + [('d128_x1_pk', 1, 1)]

if __name__ == '__main__':
    tot = 0
    for form in ('h_ts', 'h_ss'):
        for cps in ('c256', 'c32x4'):
            rs = cm_rows(form, cps); tot += len(rs)
            print(form, cps, len(rs), 'rows; max nmma', max(nmma(m) for _, m in rs), 'expect max', max(nmma(m) for _, m in rs) * 16.0)
            for r, m in rs[:9] if form == 'h_ts' and cps == 'c256' else []: print('  ', m)
    hr = handoff_rows(); he = handoff_expect([m for _, m in hr])
    print('handoff', len(hr), 'rows; expected D first rows', he[:6], 'max', max(he), 'exact in f32:', all(float(struct.unpack('<f', struct.pack('<f', x))[0]) == x for x in he))
    print('map cells', len(MAP_CELLS), 'ref cells', len(REF_CELLS), 'probes', len(PROBES))
