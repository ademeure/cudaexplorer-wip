#!/usr/bin/env python3
"""build_all.py: every GPU cell of package p01_footprint as ONE KernelBox batch (B200).
  python3 build_all.py            -> build + CPU-validate items, write plan_p01.json (no GPU)
  python3 build_all.py --run      -> also submit the batch and save raw_p01_0.json
Item groups:
  S*  item 1: full-footprint value gate at N%16==8 (sem instrument; one form per item; all 16 N = 8,24,..,248; + nmma=2 negative ctl)
  G*  item 1: gen/ timing cells re-run one cell per item (tc5_mma_all)
  A*  item 7a: sparse .ws N256 isolation (sem instrument, uniform ones, one risky cell per item) + N128/N256 controls
  B*  item 7b: E0038 idesc 0x04020010 (f16 M64 N8) with smem-descriptor version 0 (one risky cell)
  C*  item 7c: mxf4nvf4 idesc M-field width: M128 idesc | bit 24/26 (nvf4), | bit 24 (mxf4), dense bf16 | bit 24 control
  T*  item 7d: block-scaled TS single-MMA latency, mxf8 and mxf4 TS N136..256 (tc5_mma_all)
"""
import sys, json, base64, zlib, os
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, '.')
import numpy as np
from kbrun import item as mma_item, seed_u32, run_batch
from cfglib import idesc_dense, idesc_bs, sdesc
import kinds as K0
from p01lib import *

CUB = {a: open(a + '.cubin.b64').read() for a in ('tc5_sem', 'tc5x_sparse_1', 'tc5x_blockscale_1', 'tc5_mma_all')}
SEM_ART = {'i_ts': 'tc5x_sparse_1', 'hws_ts': 'tc5x_sparse_1', 'o2_ts': 'tc5x_blockscale_1'}   # else tc5_sem

def sem_cfg(idesc, a_desc=(LO, HI), b_desc=(LO, HI), nmma=1, img=0, meta_rel=0xffffffff, a_tmem_rel=256, d_rel=0):
    return [idesc & 0xffffffff, 0, a_desc[0], a_desc[1], 48 * 1024, b_desc[0], b_desc[1], d_rel, a_tmem_rel,
            384, 448, meta_rel & 0xffffffff, nmma, 256, SENT, img]

def sem_item(form, cfgs, imgs, timeout):
    art = SEM_ART.get(form, 'tc5_sem')
    flat = [w for r in cfgs for w in r]
    simg = b''.join(bytes(im.s) for im in imgs)
    timg = b''.join(im.t.astype('<u4').tobytes() for im in imgs)
    def seedb(b): return {'data_b64': base64.b64encode(zlib.compress(b, 9)).decode(), 'encoding': 'zlib+b64'}
    outs = [{'spec': 'uint32;n=%d' % len(flat), 'seed': seed_u32(flat), 'role': 'input', 'return': {'mode': 'none'}},
            {'spec': 'uint32;n=%d' % (len(cfgs) * 128 * 256), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}},
            {'spec': 'uint32;n=%d' % (3 * len(cfgs)), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'full'}},
            {'spec': 'uint32;n=%d' % (len(simg) // 4), 'seed': seedb(simg), 'role': 'input', 'return': {'mode': 'none'}},
            {'spec': 'uint32;n=%d' % (len(timg) // 4), 'seed': seedb(timg), 'role': 'input', 'return': {'mode': 'none'}}]
    params = [{'ptr': 'output', 'idx': 0}, {'scalar': 'uint32', 'value': len(cfgs)}, {'ptr': 'output', 'idx': 1},
              {'ptr': 'output', 'idx': 2}, {'ptr': 'output', 'idx': 3}, {'ptr': 'output', 'idx': 4}]
    return {'cubins': [CUB[art]], 'func_names': ['sem_' + form], 'n': 1,
            'plan': {'steps': [{'kernel': 0, 'grid': [1, 1, 1], 'block': [128, 1, 1], 'smem': 98304,
                                'params': params, 'clear_outputs': False}]},
            'outputs': outs, 'eval_timeout_s': timeout}, art

NS8 = list(range(8, 256, 16))          # 8, 24, ..., 248 (16 values, all N%16 == 8)
items, plan = [], []

# ---------------- S: item 1 full-footprint gate ----------------
SGROUPS = [('h_ss', ['bf16', 'f16', 'tf32'], (64, 128), False), ('h_ts', ['bf16', 'f16', 'tf32'], (64, 128), True),
           ('q_ss', ['e4m3', 'e5m2', 'e2m1'], (64, 128), False), ('q_ts', ['e4m3', 'e5m2', 'e2m1'], (64, 128), True),
           ('i_ss', ['s8', 'u8'], (64, 128), False), ('i_ts', ['s8', 'u8'], (64, 128), True),
           ('qs_ss', ['mxf8'], (128,), False), ('qs_ts', ['mxf8'], (128,), True),
           ('o2_ss', ['mxf4'], (128,), False), ('o2_ts', ['mxf4'], (128,), True),
           ('o4_ss', ['nvf4'], (128,), False), ('o4_ts', ['nvf4'], (128,), True)]
IMGCACHE = {}
def get_img(kind, ts, M):
    key = (kind, ts, M if ts else 0)
    if key not in IMGCACHE:
        im, A, B, CA, CB = make_img(kind, ts=ts, M=M if ts else 128)
        verify_img(kind, im, ts, M if ts else 128, CA, CB)
        IMGCACHE[key] = (im, A, B)
    return IMGCACHE[key]

for form, kinds, Ms, ts in SGROUPS:
    imgs, imgidx, cfgs, cells = [], {}, [], []
    for kind in kinds:
        for M in Ms:
            key = (kind, ts, M if ts else 0)
            if key not in imgidx:
                imgidx[key] = len(imgs); imgs.append(get_img(kind, ts, M)[0])
            Ns = [8, 24] if kind in ('s8', 'u8') else NS8
            for N in Ns:
                idf = KINDS[kind][1]
                cfgs.append(sem_cfg(idf(M, N), img=imgidx[key]))
                cells.append(dict(kind=kind, M=M, N=N, ts=ts, form=form, idesc=idf(M, N), nmma=1, img_key=list(map(str, key))))
                u = unique_checks(kind, M, N, *get_img(kind, ts, M)[1:])
                assert u['cols_distinct_per_row'], (kind, M, N)
                cells[-1]['unique'] = u
    # GPU negative control: first kind, M=Ms[-1], N=24 with nmma=2 (D = 2 ref): must FAIL the 1-MMA expectation
    kind = kinds[0]; M = Ms[-1]; key = (kind, ts, M if ts else 0)
    cfgs.append(sem_cfg(KINDS[kind][1](M, 24), img=imgidx[key], nmma=2))
    cells.append(dict(kind=kind, M=M, N=24, ts=ts, form=form, idesc=KINDS[kind][1](M, 24), nmma=2, negctl=True, img_key=list(map(str, key))))
    it, art = sem_item(form, cfgs, imgs, timeout=10.0)
    items.append(it); plan.append(dict(grp='S', name=f'S_{form}', art=art, func='sem_' + form, cells=cells))

# ---------------- B: item 7b E0038 idesc with descriptor version 0 ----------------
im, A, B = get_img('f16', False, 64)
assert idesc_dense(64, 8, 1, 0, 0) == 0x04020010
v0 = sdesc(128, 256, version=0)
it, art = sem_item('h_ss', [sem_cfg(0x04020010, a_desc=v0, b_desc=v0)], [im], timeout=3.0)
items.append(it); plan.append(dict(grp='B', name='B_E0038_v0', art=art, func='sem_h_ss', risky=True,
                                   cells=[dict(kind='f16', M=64, N=8, ts=False, form='h_ss', idesc=0x04020010, nmma=1, desc_version=0)]))

# ---------------- C: item 7c M-field width ----------------
for kind, form, bit in (('nvf4', 'o4_ss', 24), ('nvf4', 'o4_ss', 26), ('mxf4', 'o2_ss', 24), ('bf16', 'h_ss', 24)):
    im, A, B = get_img(kind, False, 128)
    idesc = KINDS[kind][1](128, 64)
    assert (idesc >> 24) & 0x1f == 8 and not (idesc >> bit) & 1
    it, art = sem_item(form, [sem_cfg(idesc | (1 << bit))], [im], timeout=3.0)
    items.append(it); plan.append(dict(grp='C', name=f'C_{kind}_bit{bit}', art=art, func='sem_' + form, risky=True,
                                       cells=[dict(kind=kind, M=128, N=64, ts=False, form=form, idesc=idesc | (1 << bit), nmma=1,
                                                   m5=((idesc | (1 << bit)) >> 24) & 0x1f, bit=bit)]))

# ---------------- A: item 7a sparse .ws N256 (uniform ones; D = 16 bf16 / 8 tf32 per MMA on the .ws M128 footprint) ----------------
def ones_img(kind):
    im = Img()
    w = {'bf16': 0x3f803f80, 'tf32': 0x3f800000}[kind]
    a = np.full(96 * 1024 // 4, w, np.uint32); im.s = bytearray(a.astype('<u4').tobytes())
    im.t[:, :] = 0; im.t[:, 128:256] = w          # meta at rel 256 (image col 0) = 0 (valid 2:4 code); TS A at rel 384 = ones
    return im
ONES = {k: ones_img(k) for k in ('bf16', 'tf32')}
def ws_cell(kind, N, sparse, sel=0):
    afmt = {'bf16': 1, 'tf32': 2}[kind]
    idesc = idesc_dense(128, N, 1, afmt, afmt, sparse=sparse, sp_id2=sel)
    exp = {'bf16': 16.0, 'tf32': 8.0}[kind]
    return idesc, exp
A_RISKY = [('hws_ss', 'bf16', 256, 1, 0), ('hws_ts', 'bf16', 256, 1, 0), ('hws_ss', 'tf32', 256, 1, 0), ('hws_ss', 'bf16', 256, 1, 1)]
A_CTL = {'hws_ss': [('bf16', 256, 0, 0), ('bf16', 128, 1, 0), ('tf32', 128, 1, 0), ('bf16', 128, 1, 1)],
         'hws_ts': [('bf16', 256, 0, 0), ('bf16', 128, 1, 0)]}
for form, kind, N, sp, sel in A_RISKY:
    idesc, exp = ws_cell(kind, N, sp, sel)
    it, art = sem_item(form, [sem_cfg(idesc, meta_rel=256 if sp else 0xffffffff, a_tmem_rel=384)], [ONES[kind]], timeout=3.0)
    items.append(it); plan.append(dict(grp='A', name=f'A_{form}_{kind}_N{N}_sp{sp}_sel{sel}', art=art, func='sem_' + form, risky=True,
                                       cells=[dict(kind=kind, M=128, N=N, form=form, sparse=sp, sel=sel, idesc=idesc, expect=exp, ws=True)]))
for form, lst in A_CTL.items():
    imgs = [ONES['bf16'], ONES['tf32']]
    cfgs, cells = [], []
    for kind, N, sp, sel in lst:
        idesc, exp = ws_cell(kind, N, sp, sel)
        cfgs.append(sem_cfg(idesc, meta_rel=256 if sp else 0xffffffff, a_tmem_rel=384, img=0 if kind == 'bf16' else 1))
        cells.append(dict(kind=kind, M=128, N=N, form=form, sparse=sp, sel=sel, idesc=idesc, expect=exp, ws=True))
    it, art = sem_item(form, cfgs, imgs, timeout=5.0)
    items.append(it); plan.append(dict(grp='A', name=f'A_ctl_{form}', art=art, func='sem_' + form, cells=cells))

# ---------------- T: item 7d block-scaled TS single-MMA latency (tc5_mma_all, grid 148) ----------------
def tcells(kind, Ns):
    out = []
    for N in Ns:
        form, fills, meta, row = K0.cell(kind, 128, N, ts=True)
        out.append((form, fills, meta, row))
    return out
TGROUPS = [('T_mxf8_ts', tcells('mxf8', list(range(136, 257, 8)))),
           ('T_mxf4_ts_N16', tcells('mxf4', list(range(144, 257, 16)))),
           ('T_mxf4_ts_N8', tcells('mxf4', list(range(136, 249, 16))))]
for name, cl in TGROUPS:
    form, fills = cl[0][0], cl[0][1]
    rows = [r for _, _, _, r in cl]
    items.append(mma_item(CUB['tc5_mma_all'], 'mma_' + form, [w for r in rows for w in r], len(rows), list(fills), grid=148, timeout=20.0))
    plan.append(dict(grp='T', name=name, art='tc5_mma_all', func='mma_' + form, fills=list(fills),
                     cells=[dict(m, row=r) for _, _, m, r in cl]))

# ---------------- G: gen/ timing cells, one cell per item ----------------
for kind, N, ts in (('e4m3', 40, False), ('nvf4', 24, True)):
    form, fills, meta, row = K0.cell(kind, 128, N, ts=ts)
    items.append(mma_item(CUB['tc5_mma_all'], 'mma_' + form, row, 1, list(fills), grid=148, timeout=5.0))
    plan.append(dict(grp='G', name=f'G_{form}_{kind}_N{N}', art='tc5_mma_all', func='mma_' + form, fills=list(fills), cells=[dict(meta, row=row)]))

def jsonable(o):
    if isinstance(o, dict): return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [jsonable(v) for v in o]
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    return o
sz = len(json.dumps(items))
ncells = sum(len(p['cells']) for p in plan)
print(f'items {len(items)}  cells {ncells}  submit size {sz / 1e6:.1f} MB', file=sys.stderr)
for p in plan: print(f"  {p['name']:28s} {p['func']:12s} {len(p['cells']):3d} cells{'  RISKY' if p.get('risky') else ''}", file=sys.stderr)
json.dump(jsonable(plan), open('plan_p01.json', 'w'), indent=0)
assert sz < 38e6
if '--run' in sys.argv:
    raw = run_batch(items, gpu_type='B200', label='p01')
    json.dump(raw, open('raw_p01_0.json', 'w'))
    print('results', len(raw.get('results') or []), 'modal_wait_s', raw.get('modal_wait_s'), file=sys.stderr)
