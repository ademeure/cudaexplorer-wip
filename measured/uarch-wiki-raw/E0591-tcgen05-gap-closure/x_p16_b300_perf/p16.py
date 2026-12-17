"""p16.py <plan|run> <B300|B200> [label] : package p16_b300_perf (E0590), every GPU cell of the package in ONE batch per GPU.
Multi-step items: each plan step = one launch (one kernel, one cfg list, its own outputs); steps of an item share one worker session.
Step types: 'tcmma' (gen_mma harness: tc5x_b300_2 on B300, tc5_mma_all on B200), 'mm2' (collector / multi-issuer ladders, tc5x_b300_8),
'clk' (clk.cu: SR_CLOCK vs globaltimer, tc5x_p16_b300_perf_1/_2), 'tm' (gen_tm 32x32b TMEM LD/ST, tc5x_b300_4 / tc5_tm3).
plan: builds and validates every item on CPU, writes plan_<gpu>.json (cells, expected values, sizes). run: submits, saves raw_<label>.json,
decodes into res_<label>.json."""
import sys, json, os, time, statistics, struct, base64, hashlib
MCP = '<scratch>/mcp'
sys.path.insert(0, MCP); sys.path.insert(0, '.')
from kbrun import *
from cfglib import *
from kinds import KINDS, cell
from sweep import summarise, lsq
from k103 import get_patched_cubin_gt

MODE, GPU = sys.argv[1], sys.argv[2]
LABEL = sys.argv[3] if len(sys.argv) > 3 else f'p16_{GPU}'
G = 148

# ---------------------------------------------------------------- cubins
def cub_patched(name, func, pj, gt):
    P = json.load(open(pj))['all']
    cache = f'cub_{name}.b64'
    if os.path.exists(cache):
        c = open(cache).read(); sha = hashlib.sha256(base64.b64decode(c)).hexdigest()
        assert sha == P['sha'], (name, sha)
        return c, sha
    c, sha = get_patched_cubin_gt(name, func, P['patch_id'], P['sha'], gpu_type=gt)
    open(cache, 'w').write(c)
    return c, sha
def cub_file(fn):
    raw = open(fn, 'rb').read(); return base64.b64encode(raw).decode(), hashlib.sha256(raw).hexdigest()

# ---------------------------------------------------------------- cells
def spcell(kind, M, N, ts=False, ws=False, meta=256):
    form, fills, m, row = cell(kind, M, N, ts=ts, ws=ws)
    row = list(row); row[0] |= (1 << 2); row[11] = meta
    m = dict(m); m['sparse'] = 1
    return form, fills, m, row
NS64 = [8, 16, 24, 32, 48, 64, 96, 128, 192, 256]
NS128 = [16, 32, 48, 64, 96, 128, 192, 256]
SP64 = [8, 16, 32, 64, 128, 256]
SP128 = [16, 32, 64, 128, 256]

def group(cells):
    from collections import OrderedDict
    g = OrderedDict()
    for form, fills, meta, row in cells: g.setdefault((form, fills), []).append((meta, row))
    return g

def dense_cells():
    c = []
    for M in (64, 128):                                   # sw_bf16.py list
        for N in range(16 if M == 128 else 8, 257, 16 if M == 128 else 8): c.append(cell('bf16', M, N))
    for k in ('f16', 'tf32', 'e4m3'):                     # sw_fmt.py ss (s8/u8 dropped: no kind::i8 on sm_103a)
        for M in (64, 128):
            for N in (NS64 if M == 64 else NS128): c.append(cell(k, M, N))
    for k in ('e5m2', 'e2m3', 'e3m2', 'e2m1'):
        for M, N in [(64, 16), (128, 16), (128, 64), (128, 256)]: c.append(cell(k, M, N))
    for N in NS128: c.append(cell('mxf8', 128, N))       # mxf4/nvf4 SS/TS K=64 N=8..256 already on B300 (x_b300 res_k64_B300.json)
    for k in ('bf16', 'tf32', 'e4m3'):                    # sw_fmt.py ts
        for M in (64, 128):
            for N in (NS64 if M == 64 else NS128): c.append(cell(k, M, N, ts=True))
    for M in (32, 64, 128):                               # sw_fmt.py ws (bf16 only: qws/iws not in tc5x_b300_2)
        for N in (64, 128, 256): c.append(cell('bf16', M, N, ws=True))
    return c

def sparse_ss_cells():
    c = []
    for k in ('bf16', 'tf32', 'e4m3'):
        for M in (64, 128):
            for N in (SP64 if M == 64 else SP128): c.append(spcell(k, M, N))
    for k in ('e2m1', 'e5m2'):
        for M, N in [(64, 16), (128, 64), (128, 256)]: c.append(spcell(k, M, N))
    for k in ('mxf8', 'mxf4', 'nvf4'):
        for N in SP128: c.append(spcell(k, 128, N))
    return c

def sparse_ts_cells():
    c = []
    for k in ('bf16', 'e4m3', 'tf32'):
        for M in (64, 128):
            for N in (SP64 if M == 64 else SP128): c.append(spcell(k, M, N, ts=True))
    for k in ('mxf4', 'nvf4'):
        for N in SP128: c.append(spcell(k, 128, N, ts=True))
    return c

def sparse_ws_cells():
    return [spcell('bf16', M, N, ws=True) for M in (32, 64, 128) for N in (64, 128)]

def smalln_cells():
    c = []
    for k in ('bf16', 'e4m3', 'mxf8'):
        for N in (8, 24, 40): c.append(cell(k, 128, N))
    for N in (8, 24): c.append(cell('bf16', 128, N, ts=True))
    return c

def sbo_cells():
    """CORE 4 (1): K=96 FP4 SS with a non-aliased smem layout (SBO 384) vs the default (LBO 128 / SBO 256, chunk 2 of 8-row group g
    = chunk 0 of group g+1). fill_a = e2m1 1.0 (0x22), fill_b = e2m1 2.0 (0x44): D/MMA = 96*2 = 192 unless A reads B's half.
    Negative control 'alias_into_B': a_off = 48K-4096 with SBO 256 -> group 15's chunk 2 lands at 48K (fill_b) -> rows 120-127 = 256/MMA.
    K=64 control at the same a_off reads only chunks 0,1 -> no alias -> 128/MMA."""
    out = []
    for kind in ('nvf4', 'mxf4'):
        base, idf, fill, fsf, exp, isint, bs = KINDS[kind]
        form = base + '_ss'
        fills = (0x22222222, 0x44444444, fsf)
        for N in (64, 256):
            for tag, k96, aoff, sbo in (('sbo256_aoff0', 1, 0, 256), ('sbo384_aoff0', 1, 0, 384), ('sbo384_tight', 1, 48 * 1024 - 6144, 384),
                                        ('alias_into_B', 1, 48 * 1024 - 4096, 256), ('k64_aoff_48k-4096', 0, 48 * 1024 - 4096, 256),
                                        ('sbo512_aoff0', 1, 0, 512)):
                desc = (8 << 16, (sbo >> 4) | (1 << 14))
                e = 192.0 if k96 else 128.0
                idesc = idf(128, N) | ((1 << 31) if k96 else 0)
                row = cfg(idesc, a_off=aoff, a_desc=desc, b_desc=desc, expect=e, check_col=N - 1)
                meta = dict(kind=kind, M=128, N=N, form=form, k96=bool(k96), tag=tag, a_off=aoff, sbo=sbo, idesc='0x%08x' % idesc,
                            expect=e, fills=['0x%08x' % x for x in fills],
                            predicted_bad_lanes=list(range(120, 128)) if tag == 'alias_into_B' else [])
                out.append((form, fills, meta, row))
    return out

# mm2 rows (gen_mma2 cfg): 0 idesc 1 a_off 2 a_lo 3 a_hi 4 b_off 5 b_lo 6 b_hi 7 d_rel 8 at 9 sfa 10 sfb 11 dstride 12 nissue 13 ladder 14 nreps 15 iters_clr
LO, HI = 8 << 16, (256 >> 4) | (1 << 14)
def mrow(idesc, dstride=0, nissue=1, ladder=(2, 4, 8, 16), nreps=3, d_rel=0):
    lad = sum((x & 0xff) << (8 * i) for i, x in enumerate(ladder))
    return [idesc & 0xffffffff, 0, LO, HI, 48 * 1024, LO, HI, d_rel, 384, 256, 320, dstride, nissue, lad, nreps, 1]
def mm2_sweep(Ns):
    steps = []
    for kind, form in (('nvf4', 'o4_ss'), ('mxf4', 'o2_ss')):
        base, idf, fill, fsf, exp, isint, bs = KINDS[kind]
        for mod in ('akeep', 'plain'):
            cl = []
            for k96 in (False, True):
                for N in Ns:
                    cl.append((dict(form=form, kind=kind, mod=mod, k96=k96, M=128, N=N, nissue=1, expect_per_mma=96 if k96 else 64,
                                    expect_v0=1441.0 * (96 if k96 else 64)), mrow(idf(128, N) | ((1 << 31) if k96 else 0))))
            steps.append(dict(type='mm2', func=f'mm2_{form}_{mod}', fills=(fill, fill, fsf), cells=cl))
    return steps
def mm2_readback():
    """CORE 4 (3): per-issuer D for issuers >= 1. cfg0 = multi-issuer ladder (issuer w writes D at d_rel + w*dstride);
    then 'readback' cfgs with nissue = 0 (no MMA, no wait) and d_rel = w*dstride: the kernel's dump reads TMEM lanes 0/32/64/96 at column
    d_rel. Expected issuer value = 1441 MMAs x per-MMA. Negative controls: column 256 (staging, = fill_sf) and a column no issuer wrote."""
    steps = []
    for kind, form, mod, k96, ni, cols in (('nvf4', 'o4_ss', 'plain', True, 4, [0, 64, 128, 192, 256]),
                                           ('mxf4', 'o2_ss', 'plain', False, 2, [0, 64, 128, 256]),
                                           ('nvf4', 'o4_ss', 'akeep', True, 2, [0, 64, 128, 256])):
        base, idf, fill, fsf, exp, isint, bs = KINDS[kind]
        pm = 96 if k96 else 64
        idesc = idf(128, 64) | ((1 << 31) if k96 else 0)
        cl = [(dict(form=form, kind=kind, mod=mod, k96=k96, M=128, N=64, nissue=ni, dstride=64, role='multi', expect_v0=1441.0 * pm),
               mrow(idesc, dstride=64, nissue=ni))]
        for col in cols:
            w = col // 64
            if col >= 256: exp, why = fsf, 'staging column (fill_sf bits)'
            elif w < ni: exp, why = f32bits(1441.0 * pm), f'issuer {w}'
            else: exp, why = None, 'no issuer wrote this column in this launch (stale/undefined; must differ from issuer value)'
            cl.append((dict(form=form, kind=kind, mod=mod, k96=k96, role='readback', col=col, issuer=w if w < ni else None,
                            expect_bits=exp, expect_why=why, issuer_value_bits=f32bits(1441.0 * pm)),
                       mrow(idesc, dstride=0, nissue=0, ladder=(0, 0, 0, 0), nreps=0, d_rel=col)))
        steps.append(dict(type='mm2', func=f'mm2_{form}_{mod}', fills=(fill, fill, fsf), cells=cl))
    return steps

# ---------------------------------------------------------------- item builder
def mitem(cub, steps, timeout=20.0):
    """<= 32 outputs per item: every step's buffers are packed into 3 outputs (inputs, res, dump), addressed with byte offsets."""
    funcs, plan = [], []
    inw, resn, dumpn = [], 0, 0
    for s in steps:
        if s['func'] not in funcs: funcs.append(s['func'])
        k = funcs.index(s['func'])
        t = s['type']
        if t in ('tcmma', 'mm2'):
            words = [w for _, r in s['cells'] for w in r]; n = len(s['cells'])
            rw = 64 * n * G if t == 'tcmma' else 256 * n * G
            dw = 256 * n if t == 'tcmma' else 4 * n
            ioff = 4 * len(inw); inw += words
            s['res_off'], s['res_words'], s['dump_off'], s['dump_words'] = 4 * resn, rw, 4 * dumpn, dw
            resn += rw; dumpn += dw
            params = [{'ptr': 'output', 'idx': 0, 'offset': ioff}, {'scalar': 'uint32', 'value': n},
                      {'ptr': 'output', 'idx': 1, 'offset': s['res_off']}, {'ptr': 'output', 'idx': 2, 'offset': s['dump_off']}] + \
                     [{'scalar': 'uint32', 'value': x & 0xffffffff} for x in s['fills']]
            grid, block, smem = G, 128, 98304
        elif t == 'clk':
            prm = s['prm'] + [0] * (8 - len(s['prm']))
            ioff = 4 * len(inw); inw += prm
            s['res_off'], s['res_words'] = 4 * resn, 64 * G; resn += 64 * G
            params = [{'ptr': 'output', 'idx': 1, 'offset': s['res_off']}, {'ptr': 'output', 'idx': 0, 'offset': ioff}]
            grid, block, smem = G, 128, 98304
        elif t == 'tm':
            nw = s['nw']
            ioff = 4 * len(inw); inw += [0] * 32
            s['res_off'], s['res_words'] = 4 * resn, G * nw * 64; resn += G * nw * 64
            params = [{'ptr': 'output', 'idx': 1, 'offset': s['res_off']}, {'ptr': 'output', 'idx': 0, 'offset': ioff}, {'scalar': 'uint32', 'value': 8}]
            grid, block, smem = G, 32 * nw, 0
        assert all(p.get('offset', 0) % 16 == 0 for p in params), (s.get('tag'), params)
        plan.append({'kernel': k, 'grid': [grid, 1, 1], 'block': [block, 1, 1], 'smem': smem, 'params': params, 'clear_outputs': False})
    outs = [{'spec': 'uint32;n=%d' % len(inw), 'seed': seed_u32(inw), 'role': 'input', 'return': {'mode': 'none'}},
            {'spec': 'uint32;n=%d' % max(resn, 4), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}},
            {'spec': 'uint32;n=%d' % max(dumpn, 4), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}}]
    # func_names must match cubins one-to-one: the same cubin is listed once per kernel entry
    return {'cubins': [cub] * len(funcs), 'func_names': funcs, 'n': 1, 'plan': {'steps': plan}, 'outputs': outs, 'eval_timeout_s': timeout}

def tc_steps(cells, tag):
    return [dict(type='tcmma', func='mma_' + form, fills=fills, cells=cl, tag=tag) for (form, fills), cl in group(cells).items()]

# ---------------------------------------------------------------- package
ITEMS = []   # (name, cub, steps, timeout)
if GPU == 'B300':
    tc, tcsha = cub_patched('tc5x_b300_2', 'mma_h_ss', 'tc5x_b300_2.patches.json', 'B300')
    m2, m2sha = cub_patched('tc5x_b300_8', 'mm2_o4_ss_plain', 'tc5x_b300_8.patches.json', 'B300')
    tmc, tmsha = cub_patched('tc5x_b300_4', 'tm_32x32b_x32', 'tc5x_b300_4.patches.json', 'B300')
    ck, cksha = cub_file('tc5x_p16_b300_perf_1.cubin')
else:
    tc, tcsha = cub_patched('tc5_mma_all', 'mma_h_ss', 'tc5_mma_all.patches.json', 'B200')
    tmc, tmsha = cub_patched('tc5_tm3', 'tm_32x32b_x32', 'tc5_tm3.patches.json', 'B200')
    ck, cksha = cub_file('tc5x_p16_b300_perf_2.cubin')
SHAS = dict(tcmma=tcsha, tm=tmsha, clk=cksha)
IDESC_BF16_256 = idesc_dense(128, 256, 1, 1, 1)
clk_steps = [dict(type='clk', func='clkmma', tag=f'clk_{nm}', prm=[mode, 200000, 10, IDESC_BF16_256, 32, 255])
             for nm, mode in (('idle0', 0), ('mma', 1), ('idle1', 0))]
tm_steps = []
for rep in range(3):
    for n in (1, 32):
        for nw in (4, 8, 16):
            tm_steps.append(dict(type='tm', func=f'tm_32x32b_x{n}', nw=nw, num=n, rep=rep, tag=f'tm_x{n}_nw{nw}_r{rep}'))
ITEMS.append(('clk', ck, clk_steps, 20.0))
ITEMS.append(('tm', tmc, tm_steps, 20.0))
ITEMS.append(('dense', tc, tc_steps(dense_cells(), 'core2_dense') + (tc_steps(sbo_cells(), 'core4_sbo') if GPU == 'B300' else []), 20.0))
ITEMS.append(('sparse_ss', tc, tc_steps(sparse_ss_cells(), 'core2_sparse_ss'), 20.0))
ITEMS.append(('sparse_ts', tc, tc_steps(sparse_ts_cells(), 'core2_sparse_ts'), 20.0))
if GPU == 'B300':
    SHAS['mm2'] = m2sha
    ITEMS.append(('smalln', tc, tc_steps(smalln_cells(), 'core2_smalln'), 6.0))
    ITEMS.append(('sparse_ws', tc, tc_steps(sparse_ws_cells(), 'core2_sparse_ws'), 6.0))
    ITEMS.append(('mm2_main', m2, mm2_sweep([16, 32, 48, 64, 96, 128, 192, 256]) + mm2_readback(), 20.0))
    ITEMS.append(('mm2_smalln', m2, mm2_sweep([8, 24]), 6.0))
    ITEMS.append(('trap_mxf8_M64', tc, tc_steps([cell('mxf8', 64, 64)], 'core2_trap'), 4.0))
    ITEMS.append(('trap_ws_M64N32', tc, tc_steps([cell('bf16', 64, 32, ws=True)], 'core2_trap'), 4.0))
    ITEMS.append(('trap_spws_M64N256', tc, tc_steps([spcell('bf16', 64, 256, ws=True)], 'core2_trap'), 4.0))

items = [mitem(c, st, to) for _, c, st, to in ITEMS]

# ---------------------------------------------------------------- CPU validation
def validate():
    tot = 0; ncells = 0
    for (nm, c, st, to), it in zip(ITEMS, items):
        sz = len(json.dumps(it)); tot += sz
        assert len(it['plan']['steps']) <= 256 and all(len(p['params']) <= 256 for p in it['plan']['steps'])
        for s in st:
            if s['type'] in ('tcmma', 'mm2'):
                for meta, r in s['cells']:
                    assert len(r) == 16 and all(0 <= w < 2 ** 32 for w in r), (nm, meta)
                    ncells += 1
                    if s['type'] == 'tcmma':
                        e = struct.unpack('<f', struct.pack('<I', r[12]))[0] if not (r[14] & 1) else r[12]
                        assert e > 0 or (r[14] & 2), (nm, meta)
                        if 'sbo' in meta:   # descriptor/footprint check: A and B footprints inside the 96 KiB arena
                            K96 = meta['k96']; sbo = meta['sbo']
                            a_end = meta['a_off'] + 15 * sbo + (2 if K96 else 1) * 128 + 128
                            b_end = 48 * 1024 + (meta['N'] // 8 - 1) * sbo + (2 if K96 else 1) * 128 + 128
                            meta['a_end'], meta['b_end'] = a_end, b_end
                            assert b_end <= 96 * 1024, meta
                            if meta['tag'] == 'alias_into_B': assert a_end > 48 * 1024, meta
                            elif meta['tag'] != 'sbo256_aoff0': assert a_end <= 48 * 1024, meta
            else:
                ncells += 1
    print(f'{GPU}: {len(items)} items, {ncells} cells, {tot / 1e6:.2f} MB payload', file=sys.stderr)
    for (nm, c, st, to), it in zip(ITEMS, items):
        print(f'  {nm:18s} steps {len(st):2d} cells {sum(len(s.get("cells", [0])) for s in st):3d} timeout {to} funcs {it["func_names"]}', file=sys.stderr)
    assert tot < 38e6
    return tot

def plan_dump():
    P = []
    for (nm, c, st, to) in ITEMS:
        P.append(dict(item=nm, timeout=to, steps=[{k: v for k, v in s.items() if k not in ('cells',)} | (
            {'cells': [dict(meta=m, row=['0x%08x' % w for w in r]) for m, r in s['cells']]} if 'cells' in s else {}) for s in st]))
    json.dump(dict(gpu=GPU, shas=SHAS, items=P), open(f'plan_{GPU}.json', 'w'), indent=1, default=str)

validate(); plan_dump()
if MODE == 'plan': sys.exit(0)

# ---------------------------------------------------------------- run + decode
raw = run_batch(items, gpu_type=GPU, label=LABEL)
json.dump(raw, open(f'raw_{LABEL}.json', 'w'))
if not raw.get('results'):
    print('BATCH FAILED', json.dumps(raw)[:2000]); sys.exit(1)
print('saved raw', f'raw_{LABEL}.json', 'gpu spent', gpu_spent(), file=sys.stderr)
