"""p04_cells.py: the whole GPU plan of package p04_cg2 (E0590), as two batches.
 A = packed, expected-legal cells (CORE 4b out-of-sample rates, CORE 4c 2-CTA sparse rates, CORE 6 controls + same-board slow-pair pair)
 B = risky cells, one per item (CORE 4a N%16==8 legality, sparse N%16==8, 2-CTA sparse N16) + a second copy of the slow-pair pair.
Each entry of PLAN[x] = dict(grp=..., cg=1|2, cub=<artifact key>, func=..., cells=[(form, fills, meta, row)], iso=bool).
Instruments reused unchanged: x_cg2b gen_cg2b.py kernels (tc5x_cg2b_1: h_ss h_ts i_ss o2_ss o4_ss o4_ts q_ss qs_ss; tc5x_cg2b_4: i_ts o2_ts
q_ts qs_ts) through cg2blib.cell, and tc5_mma_all (1-CTA, gen_mma.py) through kinds.cell (+ sw_sp.py sparse convention: idesc bit 2,
meta_rel 256). The only new binary is cub/tc5x_cg2b_1_skip1.cubin (skip_edit.py: ONE stamped MMA predicated off, @!UPT)."""
import sys, json
D = '<scratch>/tc5/x_p04_cg2'
sys.path.insert(0, D)
import cg2blib as L
from cfglib import idesc_dense
import kinds as K1

ART4 = {'i_ts', 'o2_ts', 'q_ts', 'qs_ts'}
BASE = {k: v[0] for k, v in L.KINDS.items()}

def c2(kind, M, N, ts=False, **kw):
    form, fills, meta, row = L.cell(kind, M, N, ts=ts, **kw)
    return form, fills, meta, row

def cub_of(form, skip=False):
    if skip: return 'skip1'
    return 'tc5x_cg2b_4' if form in ART4 else 'tc5x_cg2b_1'

def c1(kind, M, N, ts=False, sparse=False, tag=''):
    form, fills, meta, row = K1.cell(kind, M, N, ts=ts)
    row = list(row)
    if sparse: row[0] |= 4; row[11] = 256
    meta = dict(meta); meta.update(sparse=sparse, tag=tag, cg=1)
    return form, fills, meta, row

PLAN = {'A': [], 'B': []}
def add(batch, grp, cg, cells, iso=False, skip=False):
    # group by (form, fills); one entry per group (packed) or per cell (iso)
    from collections import OrderedDict
    g = OrderedDict()
    for c in cells: g.setdefault((c[0], c[1]), []).append(c)
    for (form, fills), cl in g.items():
        chunks = [[x] for x in cl] if iso else [cl]
        for ch in chunks:
            if cg == 2: cub = cub_of(form, skip); func = 'cg2b_' + form
            else: cub = 'tc5_mma_all'; func = 'mma_' + form
            PLAN[batch].append(dict(grp=grp, cg=cg, cub=cub, func=func, cells=ch, iso=iso))

NS16 = list(range(16, 257, 16))
NB = [144, 160, 176, 208, 224, 240]
# ---- CORE 4b: out-of-sample SS rates (never-run cells) ----
for kind in ('e4m3', 's8', 'mxf8', 'mxf4'):
    cells = [c2(kind, M, N, tag='b_ss_new') for M in (128, 256) for N in NB]
    if kind == 's8':
        cells += [c2('u8', M, N, tag='b_ss_kind') for M in (128, 256) for N in NS16 if N not in (64, 256)]
    add('A', 'b_ss', 2, cells)
for kind in ('f16', 'tf32', 'e5m2', 'e2m3', 'e3m2', 'e2m1'):
    add('A', 'b_ss', 2, [c2(kind, M, N, tag='b_ss_kind') for M in (128, 256) for N in NS16 if N not in (64, 256)])
# TS for e4m3/s8/mxf8/mxf4 at the N never run (ts4 covered 16/32/64/96/128/256)
for kind in ('e4m3', 's8', 'mxf8', 'mxf4'):
    add('A', 'b_ts', 2, [c2(kind, M, N, ts=True, tag='b_ts_new') for M in (128, 256) for N in (48, 80, 112) + tuple(NB)])
# ---- CORE 4c: 2-CTA sparse rates at N other than 64/256 (N16 isolated in B) ----
NC = [32, 48, 80, 96, 112, 128, 160, 192, 224]
for kind, ts, Ms in (('bf16', False, (128, 256)), ('bf16', True, (128, 256)), ('e4m3', False, (128, 256)), ('s8', False, (128, 256)),
                     ('mxf8', False, (256,)), ('nvf4', False, (256,))):
    add('A', 'c_sp', 2, [c2(kind, M, N, ts=ts, sparse=True, tag='c_sp') for M in Ms for N in NC])
# ---- CORE 6.2: gate controls (unpatched h_ss) ----
add('A', 'ctl', 2, [
    c2('bf16', 256, 64, expect=16.5, tag='ctl_expect'),                                         # bad_val = 74*128*64 per rank
    c2('bf16', 256, 64, idesc=idesc_dense(256, 80, 1, 1, 1), W=64, tag='ctl_dev_footprint_M256'),  # device writes 80 cols: bad_sent = 74*128*16
    c2('bf16', 128, 64, idesc=idesc_dense(128, 96, 1, 1, 1), W=32, tag='ctl_dev_footprint_M128'),  # device writes 48 cols/CTA: bad_sent = 74*128*16
    c2('bf16', 256, 64, tag='ctl_pos')])                                                         # 0
# device-side skipped MMA (patched cubin): stamps on -> one MMA missing; stamps off (spre 0xff) -> positive control in the same binary
add('A', 'skip', 2, [c2('bf16', 256, 64, tag='skip1_M256'), c2('bf16', 128, 64, tag='skip1_M128'),
                     c2('bf16', 256, 64, spre=0xff, tag='skip1_pos_nostamps')], skip=True)
# ---- CORE 6.1: same-board slow pairs: 2-CTA TS N16 and 1-CTA TS N16 in one batch (both batches) ----
for b in ('A', 'B'):
    add(b, 'slow2', 2, [c2('bf16', 128, 16, ts=True, tag='slow2_a'), c2('bf16', 128, 16, ts=True, tag='slow2_b'),
                        c2('bf16', 256, 16, ts=True, tag='slow2_m256')])
    add(b, 'slow1', 1, [c1('bf16', 128, 16, ts=True, tag='slow1_a'), c1('bf16', 128, 16, ts=True, tag='slow1_b'),
                        c1('bf16', 64, 16, ts=True, tag='slow1_m64')])
# ---- CORE 4a: legality at N%16==8, N72..248 (risky, one per item) ----
DESIGN = [('bf16', False, 128, 72), ('bf16', True, 256, 248), ('e4m3', False, 256, 88), ('e4m3', True, 128, 232),
          ('s8', False, 128, 104), ('s8', True, 256, 216), ('u8', False, 256, 120), ('u8', True, 128, 200),
          ('tf32', False, 128, 136), ('tf32', True, 256, 184), ('nvf4', False, 256, 152), ('nvf4', True, 128, 168),
          ('mxf8', False, 128, 168), ('mxf8', True, 256, 152), ('mxf4', False, 256, 184), ('mxf4', True, 128, 136)]
add('B', 'a_leg', 2, [c2(k, M, N, ts=ts, tag='a_leg') for k, ts, M, N in DESIGN], iso=True)
add('B', 'a_leg_sp2', 2, [c2('s8', 128, 72, sparse=True, tag='a_leg_sp2'), c2('s8', 256, 248, sparse=True, tag='a_leg_sp2')], iso=True)
add('B', 'a_leg_sp1', 1, [c1('s8', 128, 24, sparse=True, tag='a_leg_sp1'), c1('s8', 128, 72, sparse=True, tag='a_leg_sp1'),
                          c1('s8', 64, 40, sparse=True, tag='a_leg_sp1')], iso=True)
add('B', 'c_sp16', 2, [c2('bf16', 128, 16, sparse=True, tag='c_sp16'), c2('bf16', 256, 16, sparse=True, tag='c_sp16')], iso=True)

if __name__ == '__main__':
    for b in PLAN:
        print(b, 'items', len(PLAN[b]), 'cells', sum(len(e['cells']) for e in PLAN[b]))
        from collections import Counter
        print('  ', Counter(e['cub'] for e in PLAN[b]), Counter(e['grp'] for e in PLAN[b]))
