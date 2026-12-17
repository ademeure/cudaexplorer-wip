# p09_plan.py: build every GPU cell of package p09_cg2desc_sparse (E0590) as ONE batch plan; CPU-validate models; save plan.pkl.
# Items (id: instrument, what):  S* = grouped safe cells; C* = CORE 5 idesc-bit cells; r* = isolated risky cells (one per item).
import sys, pickle, json
sys.path.insert(0, '<scratch>/tc5/x_p09_cg2desc_sparse')
from p09lib import *
from p09lib import _T
rng = np.random.default_rng(590009)
PLAN = []   # list of dict(id, func, cfgs, imgs, cells(list of meta dicts), timeout, risky)
def add(iid, func, cells, imgs, timeout=5.0, risky=False):
    PLAN.append(dict(id=iid, func=func, cfgs=[c['cfg'] for c in cells], imgs=imgs, cells=cells, timeout=timeout, risky=risky))

# =============== CORE 1: descriptor laws under cta_group::2 (cg2s_h_ss, bf16 dense, address tags) ===============
HALF = 49152; NT = HALF // 2
def tag_pair(which):
    """which='A': A half [0,48K) = rank-distinct tags, B half = identity (K-major (128,256), 128 local rows, B[l,k]=1 iff k==l%16);
    which='B': A half identity, B half tags. tag index = rank*NT + (addr % HALF)//2."""
    out = []
    for r in range(2):
        img = Img()
        tags = np.zeros(NT, dtype=np.uint32); tags[:] = (np.arange(NT) + r * NT)
        codes = (np.array([0])[0] + 0)  # noqa
        tb = np.array([int(x) for x in np.asarray(sys.modules['p09lib']._T)[r * NT:(r + 1) * NT]], dtype='<u2').tobytes()
        ident = kmaj(0, 128, 16, 2, 128, 256)
        base_tag, base_id = (0, HALF) if which == 'A' else (HALF, 0)
        img.s[base_tag:base_tag + HALF] = tb
        for l in range(128):
            for k in range(16):
                v = 0x3f80 if k == l % 16 else 0
                a = base_id + int(ident[l, k]); img.s[a] = v & 0xff; img.s[a + 1] = v >> 8
        out.append(img)
    return out
TAGA, TAGB = tag_pair('A'), tag_pair('B')
IDL, IDH = sdesc(128, 256)
LAYOUTS = {  # name: (major, swz, lbo, sbo, bo, start_off)
    'K none (2048,128)': ('K', 0, 2048, 128, 0, 0),
    'K none (4112,2832)': ('K', 0, 4112, 2832, 0, 0),
    'K none (128,256) start+400': ('K', 0, 128, 256, 0, 400),
    'K 128B SBO1152': ('K', 2, 16, 1152, 0, 0),
    'K 128B SBO1024 bo5': ('K', 2, 16, 1024, 5, 0),
    'K 64B SBO640 bo3': ('K', 4, 16, 640, 3, 0),
    'K 32B SBO384 bo1': ('K', 6, 16, 384, 1, 0),
    'MN none (128,2048)': ('MN', 0, 128, 2048, 0, 0),
    'MN 128B (2048,1024)': ('MN', 2, 2048, 1024, 0, 0),
    'MN 32B (512,256)': ('MN', 6, 512, 256, 0, 0),
}
def addr_model(lay, R, start):
    major, swz, lbo, sbo, bo, so = lay
    f = kmaj if major == 'K' else mnmaj
    return f(start + so, R, 16, 2, lbo, sbo, swz, bo)
def tag_cell(name, tagged, lay_name, M, N, d_rel=0, ncols=None, risky_note=None):
    lay = LAYOUTS[lay_name]; major, swz, lbo, sbo, bo, so = lay
    rows_a, rows_b = M // 2, N // 2
    desc = sdesc(lbo, sbo, base_off=bo, swizzle=swz)
    if tagged == 'A':
        cfg = cfg_cg2s(idesc_dense(M, N, 1, 1, 1, a_major=1 if major == 'MN' else 0), a_off=so, a_desc=desc, b_desc=(IDL, IDH),
                       d_rel=d_rel, ncols=ncols or 64 * ((N + (d_rel & 0xffff) + 63) // 64), img=0)
        am = addr_model(lay, rows_a, 0)                    # local rows x 16
        exp = np.zeros((M, N), dtype=np.int64); riv = {'no_split(1-CTA rows, rank0)': np.zeros((M, N), dtype=np.int64)}
        am_full = addr_model(lay, M, 0)
        if swz: riv['swizzle ignored'] = np.zeros((M, N), dtype=np.int64); am_ns = addr_model((major, 0, lbo, sbo, bo, so), rows_a, 0)
        if bo: riv['bo ignored'] = np.zeros((M, N), dtype=np.int64); am_nb = addr_model((major, swz, lbo, sbo, 0, so), rows_a, 0)
        if not swz: riv['LBO/SBO swapped'] = np.zeros((M, N), dtype=np.int64); am_sw = addr_model((major, swz, sbo, lbo, bo, so), rows_a, 0)
        for m in range(M):
            r, ml = m // rows_a, m % rows_a
            for n in range(N):
                k = n % 16
                exp[m, n] = r * NT + int(am[ml, k]) // 2
                riv['no_split(1-CTA rows, rank0)'][m, n] = int(am_full[m, k]) // 2 if am_full[m, k] < HALF else -9
                if swz: riv['swizzle ignored'][m, n] = r * NT + int(am_ns[ml, k]) // 2
                if bo: riv['bo ignored'][m, n] = r * NT + int(am_nb[ml, k]) // 2
                if not swz: riv['LBO/SBO swapped'][m, n] = r * NT + int(am_sw[ml, k]) // 2 if am_sw[ml, k] < HALF else -9
        assert am.max() < HALF and am.min() >= 0, (name, am.max())
        imgs = TAGA
    else:
        cfg = cfg_cg2s(idesc_dense(M, N, 1, 1, 1, b_major=1 if major == 'MN' else 0), a_desc=(IDL, IDH), b_off=HALF + so, b_desc=desc,
                       d_rel=d_rel, ncols=ncols or 64 * ((N + 63) // 64), img=0)
        bm = addr_model(lay, rows_b, 0)
        exp = np.zeros((M, N), dtype=np.int64); riv = {'no_split(1-CTA rows, rank0)': np.zeros((M, N), dtype=np.int64)}
        bm_full = addr_model(lay, N, 0)
        if bo: riv['bo ignored'] = np.zeros((M, N), dtype=np.int64); bm_nb = addr_model((major, swz, lbo, sbo, 0, so), rows_b, 0)
        if not swz: riv['LBO/SBO swapped'] = np.zeros((M, N), dtype=np.int64); bm_sw = addr_model((major, swz, sbo, lbo, bo, so), rows_b, 0)
        for m in range(M):
            k = m % 16
            for n in range(N):
                r, nl = n // rows_b, n % rows_b
                exp[m, n] = r * NT + int(bm[nl, k]) // 2
                riv['no_split(1-CTA rows, rank0)'][m, n] = int(bm_full[n, k]) // 2 if bm_full[n, k] < HALF else -9
                if bo: riv['bo ignored'][m, n] = r * NT + int(bm_nb[nl, k]) // 2
                if not swz: riv['LBO/SBO swapped'][m, n] = r * NT + int(bm_sw[nl, k]) // 2 if bm_sw[nl, k] < HALF else -9
        assert bm.max() < HALF, (name, bm.max())
        imgs = TAGB
    return dict(name=name, kind='tag', tagged=tagged, M=M, N=N, d_rel=d_rel, layout=lay_name, cfg=cfg, exp=exp, rivals=riv, imgs=imgs)
def tag_item(iid, cells, timeout=5.0, risky=False):
    # all cells of one item share one image pair per tagged operand: images [TAGA0, TAGA1, TAGB0, TAGB1]
    for c in cells: c['cfg'][15] = 0 if c['tagged'] == 'A' else 2
    add(iid, 'cg2s_h_ss', cells, TAGA + TAGB, timeout, risky)
for M, iid in ((256, 'S1'), (128, 'S2')):
    cells = []
    names = list(LAYOUTS) if M == 256 else ['K none (2048,128)', 'K 128B SBO1152', 'K 128B SBO1024 bo5', 'K 32B SBO384 bo1', 'MN none (128,2048)', 'MN 128B (2048,1024)']
    for ln in names: cells.append(tag_cell(f'cg2 M{M} N64 A-tag {ln}', 'A', ln, M, 64))
    for ln in ['K none (2048,128)', 'K 128B SBO1024 bo5', 'MN none (128,2048)'] + (['K 32B SBO384 bo1'] if M == 256 else []):
        cells.append(tag_cell(f'cg2 M{M} N64 B-tag {ln}', 'B', ln, M, 64))
    cells.append(tag_cell(f'cg2 M{M} N{256 if M == 256 else 128} B-tag K none (128,256) (B split at max N)', 'B', 'K none (128,256) start+400', M, 256 if M == 256 else 128))
    cells.append(tag_cell(f'cg2 M{M} N64 A-tag D col +2', 'A', 'K none (2048,128)', M, 64, d_rel=2, ncols=128))
    cells.append(tag_cell(f'cg2 M{M} N64 A-tag D col +100', 'A', 'K none (2048,128)', M, 64, d_rel=100, ncols=192))
    tag_item(iid, cells)

# =============== CORE 1: TS-A (cg2s_h_ts) tags in TMEM ===============
def ts_pair():
    out = []
    for r in range(2):
        img = Img()
        ident = kmaj(0, 128, 16, 2, 128, 256)
        for l in range(128):
            for k in range(16):
                v = 0x3f80 if k == l % 16 else 0
                a = HALF + int(ident[l, k]); img.s[a] = v & 0xff; img.s[a + 1] = v >> 8
        L = np.arange(128)[:, None]; C = np.arange(64)[None, :]
        i0 = ((r * 128 + L) * 64 + C) * 2
        img.t[:, :64] = _T[i0] | (_T[i0 + 1] << 16)
        out.append(img)
    return out
TSI = ts_pair()
def ts_tag_idx(r, lane, col, h): return ((r * 128 + lane) * 64 + col) * 2 + h
def ts_cell(name, M, N, acol=0, alane=0, d_rel=0):
    cfg = cfg_cg2s(idesc_dense(M, N, 1, 1, 1), a_desc=(IDL, IDH), b_desc=(IDL, IDH), a_tmem_rel=(256 + acol) | (alane << 16), d_rel=d_rel,
                   ncols=64 * ((N + (d_rel & 0xffff) + 63) // 64), img=0)
    exp = np.zeros((M, N), dtype=np.int64); riv = {}
    if M == 256:
        for m in range(M):
            for n in range(N): k = n % 16; exp[m, n] = ts_tag_idx(m // 128, m % 128, acol + k // 2, k % 2)
    else:
        riv = {'A lane = m%64 (low half)': np.zeros((M, N), dtype=np.int64), 'A lane = 64+m%64 (high half)': np.zeros((M, N), dtype=np.int64)}
        for m in range(M):
            for n in range(N):
                k = n % 16; r, ml = m // 64, m % 64
                exp[m, n] = ts_tag_idx(r, 64 * (n // (N // 2)) + ml, acol + k // 2, k % 2)   # hypothesis: A read at the D lane of (m, n)
                riv['A lane = m%64 (low half)'][m, n] = ts_tag_idx(r, ml, acol + k // 2, k % 2)
                riv['A lane = 64+m%64 (high half)'][m, n] = ts_tag_idx(r, 64 + ml, acol + k // 2, k % 2)
    if acol:
        riv['A col offset ignored'] = exp - 2 * acol
    return dict(name=name, kind='tstag', tagged='A', M=M, N=N, d_rel=d_rel, cfg=cfg, exp=exp, rivals=riv, imgs=TSI)
cells = [ts_cell('cg2 TS M256 N64 a+0', 256, 64), ts_cell('cg2 TS M256 N64 a col +4', 256, 64, acol=4), ts_cell('cg2 TS M256 N128 a+0', 256, 128),
         ts_cell('cg2 TS M128 N64 a+0', 128, 64), ts_cell('cg2 TS M128 N64 a col +8', 128, 64, acol=8)]
add('S3', 'cg2s_h_ts', cells, TSI)

# risky cg2 TMEM offsets (one per item)
c = tag_cell('cg2 M256 N64 A-tag D col +1 (odd)', 'A', 'K none (2048,128)', 256, 64, d_rel=1, ncols=128); tag_item('r12', [c], 3.0, True)
add('r13', 'cg2s_h_ts', [ts_cell('cg2 TS M256 N64 a col +2', 256, 64, acol=2)], TSI, 3.0, True)
c = tag_cell('cg2 M256 N64 A-tag D lane +32', 'A', 'K none (2048,128)', 256, 64, d_rel=32 << 16); tag_item('r14', [c], 3.0, True)
add('r15', 'cg2s_h_ts', [ts_cell('cg2 TS M256 N64 a lane +32', 256, 64, alane=32)], TSI, 3.0, True)

# =============== CORE 1+2: sparse under cta_group::2 (sem2c_*) ===============
def sp2_cell(name, kind, M, N=64, sel=0, meta_col=256, meta_lane=0, rivals=()):
    cs = sparse_case(rng, kind, M, N, True, sel=sel, meta_col=meta_col, meta_lane=meta_lane)
    law = ref_from(cs, law_loc(cs, sel=sel, cg2=True))
    assert law is not None and np.array_equal(np.nan_to_num(law, nan=1e30), np.nan_to_num(cs['ref'], nan=1e30)), name
    riv = {}
    for rn in rivals:
        if rn == 'meta col offset ignored': riv[rn] = ref_from(cs, law_loc(cs, sel=sel, cg2=True, col_shift=-((meta_col - 256) & ~1)))
        if rn == 'selector ignored': riv[rn] = ref_from(cs, law_loc(cs, sel=0, cg2=True))
        if rn == 'M128 law per CTA (M=128 cg2)': riv[rn] = ref_from(cs, law_loc(cs, sel=sel, cg2=True, mloc_override=128))
    cfg = cfg_sem(cs['idesc'], a_desc=cs['ad'], b_desc=cs['bd'], meta_rel=cs['meta_rel'], w12=1 | (3 << 8), ncols=64 * ((N + 63) // 64))
    return dict(name=name, kind='sp2', spkind=kind, M=M, N=N, cfg=cfg, ref=cs['ref'], rivals=riv, dmap=cs['dmap'], isint=KIND[kind]['isint'], imgs=cs['imgs'])
def sp2_item(iid, func, cells, timeout=5.0, risky=False):
    imgs = []
    for q, c in enumerate(cells): c['cfg'][15] = q; imgs += c['imgs']
    add(iid, func, cells, imgs, timeout, risky)
sp2_item('S4', 'sem2c_h_ss', [
    sp2_cell('cg2 sparse tf32 M256 N64', 'tf32', 256, rivals=['M128 law per CTA (M=128 cg2)']),
    sp2_cell('cg2 sparse tf32 M128 N64', 'tf32', 128, rivals=['M128 law per CTA (M=128 cg2)']),
    sp2_cell('cg2 sparse f16 M256 N64', 'f16', 256),
    sp2_cell('cg2 sparse f16 M128 N64', 'f16', 128, rivals=['M128 law per CTA (M=128 cg2)']),
    sp2_cell('cg2 sparse tf32 M256 N64 sel1', 'tf32', 256, sel=1, rivals=['selector ignored']),
    sp2_cell('cg2 sparse f16 M128 N64 sel1', 'f16', 128, sel=1, rivals=['selector ignored']),
    sp2_cell('cg2 sparse bf16 M256 N64 meta col +2 (258)', 'bf16', 256, meta_col=258, rivals=['meta col offset ignored']),
    sp2_cell('cg2 sparse bf16 M128 N64 meta col +2 (258)', 'bf16', 128, meta_col=258, rivals=['meta col offset ignored']),
])
sp2_item('S5', 'sem2c_q_ss', [
    sp2_cell('cg2 sparse e4m3 M256 N64 meta col +2 (258)', 'e4m3', 256, meta_col=258, rivals=['meta col offset ignored']),
    sp2_cell('cg2 sparse e4m3 M128 N64 meta col +2 (258)', 'e4m3', 128, meta_col=258, rivals=['meta col offset ignored']),
    sp2_cell('cg2 sparse e5m2 M256 N64', 'e5m2', 256),
])
sp2_item('S8', 'sem2c_i_ss', [
    sp2_cell('cg2 sparse u8 M256 N64', 'u8', 256), sp2_cell('cg2 sparse u8 M128 N64', 'u8', 128, rivals=['M128 law per CTA (M=128 cg2)']),
    sp2_cell('cg2 sparse s8 M256 N64', 's8', 256)])
sp2_item('r1', 'sem2c_h_ss', [sp2_cell('cg2 sparse bf16 M256 N64 sel2', 'bf16', 256, sel=2)], 3.0, True)
sp2_item('r2', 'sem2c_h_ss', [sp2_cell('cg2 sparse bf16 M256 N64 sel3', 'bf16', 256, sel=3)], 3.0, True)
sp2_item('r16', 'sem2c_h_ss', [sp2_cell('cg2 sparse bf16 M256 N64 meta lane +32', 'bf16', 256, meta_lane=32)], 3.0, True)

# block-scaled under cg2 (new build sem2c_qs_ss / sem2c_o2_ss)
def sf_pair(which, kind='mxf8'):
    """dense data all 1.0 everywhere in smem; SF codes: which in SA1 (rank/col code in SFA), SA2 (lane code in SFA), SB1, SB2; other SF=127."""
    out = []
    one = 0x38 if kind == 'mxf8' else 0x22   # e4m3 1.0 ; e2m1 1.0 packed twice (0x2|0x2<<4)
    for r in range(2):
        img = Img(); img.s[:] = bytes([one]) * len(img.s)
        img.t[:, 128:256] = 0x7f7f7f7f
        if which in ('SA1', 'SB1'):
            c0 = 128 if which == 'SA1' else 192
            for c in range(64): img.t[:, c0 + c] = (100 + r * 64 + c) * 0x01010101
        else:
            c0 = 128 if which == 'SA2' else 192
            for l in range(128): img.t[l, c0:c0 + 64] = (60 + l) * 0x01010101
        out.append(img)
    return out
def sf_cell(name, which, M, N=64, sfa=384, sfb=448):
    cfg = cfg_sem(idesc_bs(M, N, 0, 0, 1), a_desc=(IDL, IDH), b_desc=(IDL, IDH), sfa_rel=sfa, sfb_rel=sfb, w12=1 | (3 << 8), ncols=64)
    return dict(name=name, kind='sfmap', which=which, M=M, N=N, sfa=sfa, sfb=sfb, cfg=cfg, imgs=sf_pair(which))
cells = []
for M in (256, 128):
    for w in ('SA1', 'SA2', 'SB1', 'SB2'): cells.append(sf_cell(f'cg2 mxf8 M{M} N64 SF map {w}', w, M))
cells += [sf_cell('cg2 mxf8 M256 N64 SFA col +2', 'SA1', 256, sfa=386), sf_cell('cg2 mxf8 M256 N64 SFB col +2', 'SB1', 256, sfb=450),
          sf_cell('cg2 mxf8 M256 N64 SFA lane +32', 'SA2', 256, sfa=384 | (32 << 16)), sf_cell('cg2 mxf8 M256 N64 SFB lane +32', 'SB2', 256, sfb=448 | (32 << 16))]
cells.append(sp2_cell('cg2 sparse mxf8 M256 N64 (block-scaled sparse values)', 'mxf8', 256))
sp2_item('S6', 'sem2c_qs_ss', cells)
dc = dense_case(rng, 'mxf4', 256, 64, cg2=True)
dcell = dict(name='cg2 dense mxf4 M256 N64 (control)', kind='dense2', spkind='mxf4', M=256, N=64, isint=False, ref=dc['ref'],
             dmap=[(m // 128, m % 128) for m in range(256)], rivals={},
             cfg=cfg_sem(dc['idesc'], a_desc=dc['ad'], b_desc=dc['bd'], w12=1 | (3 << 8), ncols=64), imgs=dc['imgs'])
sp2_item('S7', 'sem2c_o2_ss', [sp2_cell('cg2 sparse mxf4 M256 N64 (block-scaled sparse values)', 'mxf4', 256), dcell])

# =============== CORE 2: 1-CTA sparse gaps ===============
def sp1_cell(name, kind, M=128, N=64, sel=0, meta_col=256, rivals=()):
    cs = sparse_case(rng, kind, M, N, False, sel=sel, meta_col=meta_col)
    law = ref_from(cs, law_loc(cs, sel=sel, cg2=False))
    assert np.array_equal(np.nan_to_num(law, nan=1e30), np.nan_to_num(cs['ref'], nan=1e30)), name
    riv = {}
    for rn in rivals:
        if rn == 'meta col offset ignored': riv[rn] = ref_from(cs, law_loc(cs, sel=sel, cg2=False, col_shift=-((meta_col - 256) & ~1)))
        if rn == 'selector ignored': riv[rn] = ref_from(cs, law_loc(cs, sel=0, cg2=False))
        if rn == 'odd col rounded down': riv[rn] = ref_from(cs, law_loc(cs, sel=sel, cg2=False, col_shift=-1))
    cfg = cfg_sem(cs['idesc'], a_desc=cs['ad'], b_desc=cs['bd'], meta_rel=cs['meta_rel'], w12=1, ncols=64 * ((N + 63) // 64))
    return dict(name=name, kind='sp1', spkind=kind, M=M, N=N, cfg=cfg, ref=cs['ref'], rivals=riv, dmap=[(0, l) for l in range(M)] if M == 128 else [(0, (m // 16) * 32 + m % 16) for m in range(M)],
                isint=KIND[kind]['isint'], imgs=cs['imgs'], case=cs)
def sp1_item(iid, func, cells, timeout=5.0, risky=False):
    imgs = []
    for q, c in enumerate(cells): c['cfg'][15] = q; imgs += c['imgs']
    add(iid, func, cells, imgs, timeout, risky)
# (6) sparse selector >= 1 on e5m2, s8, sub-byte (expected 715; value-checked against meta+sel if they run)
sp1_item('r3', 'sem_q_ss', [sp1_cell('1CTA sparse e5m2 M128 N64 sel1', 'e5m2', sel=1, rivals=['selector ignored'])], 3.0, True)
sp1_item('r4', 'sem_i_ss', [sp1_cell('1CTA sparse s8 M128 N64 sel1', 's8', sel=1, rivals=['selector ignored'])], 3.0, True)
sp1_item('r5', 'sem_q_ss', [sp1_cell('1CTA sparse e2m1 M128 N64 sel1', 'e2m1', sel=1, rivals=['selector ignored'])], 3.0, True)
sp1_item('r6', 'sem_q_ss', [sp1_cell('1CTA sparse e3m2 M128 N64 sel1', 'e3m2', sel=1, rivals=['selector ignored'])], 3.0, True)
# (7) odd metadata columns other than 257; selector 1 with an offset metadata column
sp1_item('r8', 'sem_h_ss', [sp1_cell('1CTA sparse bf16 M128 N64 meta col 259', 'bf16', meta_col=259, rivals=['odd col rounded down'])], 3.0, True)
sp1_item('r9', 'sem_q_ss', [sp1_cell('1CTA sparse e4m3 M128 N64 meta col 259', 'e4m3', meta_col=259, rivals=['odd col rounded down'])], 3.0, True)
sp1_item('r10', 'sem_h_ss', [sp1_cell('1CTA sparse bf16 M128 N64 meta col 258 sel1 (reads 259)', 'bf16', sel=1, meta_col=258, rivals=['meta col offset ignored', 'selector ignored'])], 3.0, True)
sp1_item('r11', 'sem_h_ss', [sp1_cell('1CTA sparse f16 M128 N64 meta col 260 sel1', 'f16', sel=1, meta_col=260, rivals=['meta col offset ignored', 'selector ignored']),
                             sp1_cell('1CTA sparse tf32 M128 N64 meta col 262 sel1', 'tf32', sel=1, meta_col=262, rivals=['meta col offset ignored', 'selector ignored'])], 3.0, True)
# (3) mxf4 TS sparse (tc5x_blockscale_1 sem_o2_ts)
def to_ts(cell, acol=100):
    cs = cell['case']; k = KIND[cs['kind']]; per32 = 32 // k['bits']; ac = cs['ac']
    words = np.zeros((128, ac.shape[1] // per32), dtype=np.uint64)
    for e in range(per32): words |= (ac[:, e::per32].astype(np.uint64) & ((1 << k['bits']) - 1)) << np.uint64(e * k['bits'])
    for m in range(cs['M']): cell['imgs'][0].t[m, acol:acol + words.shape[1]] = words[m].astype(np.uint32)
    cell['cfg'][1] |= 0x80000000; cell['cfg'][8] = 256 + acol
    return cell
c1 = to_ts(sp1_cell('1CTA sparse mxf4 TS M128 N64', 'mxf4'))
dc = dense_case(rng, 'mxf4', 128, 64)
c2 = dict(name='1CTA dense mxf4 TS M128 N64 (control)', kind='dense1', spkind='mxf4', M=128, N=64, isint=False, ref=dc['ref'], rivals={},
          dmap=[(0, l) for l in range(128)], cfg=cfg_sem(dc['idesc'], a_desc=dc['ad'], b_desc=dc['bd'], ncols=64), imgs=dc['imgs'],
          case=dict(kind='mxf4', ac=dc['ac'], M=128))
c2 = to_ts(c2)
for c_ in (c1, c2): c_['imgs'][0].t[:, 128:256] = 0x7f7f7f7f
sp1_item('S9', 'sem_o2_ts', [c1, c2])
# (4) 8-bit .ws TS sparse (new build tc5x_p09_cg2desc_sparse_2: sem_qws_ts / sem_iws_ts)
def ws_cell(name, kind, M, N=64, sparse=True):
    k = KIND[kind]
    if sparse:
        cs = sparse_case(rng, kind, M, N, False)
        ref = cs['ref']; idesc = cs['idesc']; ac = cs['ac']
        meta = rng.integers(0, 2 ** 32, size=(128, 256), dtype=np.uint64).astype(np.uint32)
        for m in range(M):
            for g in range(cs['codes'].shape[1]):
                for b_ in range(128 // M):
                    w = int(meta[M * b_ + m, g // 8]); meta[M * b_ + m, g // 8] = (w & ~(0xf << 4 * (g % 8))) | (int(cs['codes'][m, g]) << 4 * (g % 8))
        cs['imgs'][0].t[:, :] = meta
    else:
        dc = dense_case(rng, kind, M, N); ref = dc['ref']; idesc = dc['idesc']; ac = dc['ac']; cs = dc; meta = None
    nb = 128 // M; C = N * M // 128
    img = cs['imgs'][0]
    if sparse:
        # metadata copy per lane block: block b reads lane M*b + m (8-bit law, col meta + g//8, nibble g%8)
        pass
    per32 = 4; words = np.zeros((M, ac.shape[1] // per32), dtype=np.uint64)
    for e in range(per32): words |= (ac[:, e::per32].astype(np.uint64) & 0xff) << np.uint64(8 * e)
    for b in range(nb):
        for m in range(M): img.t[M * b + m, 100:100 + words.shape[1]] = words[m].astype(np.uint32)
    cfg = cfg_sem(idesc, a_off=0x80000000, a_desc=cs['ad'], b_desc=cs['bd'], a_tmem_rel=356, meta_rel=256 if sparse else 0xffffffff, ncols=64)
    # D (ws): lane m + M*(n div C), col n mod C
    return dict(name=name, kind='ws', spkind=kind, M=M, N=N, C=C, cfg=cfg, ref=ref, rivals={}, isint=k['isint'], imgs=[img])
sp1_item('S10', 'sem_qws_ts', [ws_cell('1CTA .ws TS dense e4m3 M128 N64 (control)', 'e4m3', 128, sparse=False), ws_cell('1CTA .ws TS dense e4m3 M64 N64 (control)', 'e4m3', 64, sparse=False)])
sp1_item('S11', 'sem_qws_ts', [ws_cell('1CTA .ws TS sparse e4m3 M128 N64', 'e4m3', 128), ws_cell('1CTA .ws TS sparse e4m3 M64 N64', 'e4m3', 64), ws_cell('1CTA .ws TS sparse e4m3 M32 N64', 'e4m3', 32)])
sp1_item('S12', 'sem_iws_ts', [ws_cell('1CTA .ws TS dense u8 M128 N64 (control)', 'u8', 128, sparse=False), ws_cell('1CTA .ws TS sparse u8 M64 N64', 'u8', 64)])
# (5) 64B / 32B swizzle sparse (tc5_sem); 32B also tests K-major swizzled LBO (B reads 64 B of K per row > one 32-B atom row)
CV = {}
def swz_cell(name, kind, swz, a_kb=0, lbo_b=16, sbo_b=None, bo=0):
    k = KIND[kind]; eb = k['bits'] // 8; M, N = 128, 64
    S = SWZ_S[swz]
    a_row = 64 if swz == 4 else 32           # bytes of compressed A per row stored (2 K-blocks at 64B, 1 at 32B)
    b_row = 64
    av = rng.choice(VALS[kind], size=(M, a_row // eb)).astype(float); bv = rng.choice(VALS[kind], size=(N, b_row // eb)).astype(float)
    ac = pack(np.vectorize(k['enc'])(av).astype(np.int64), k['bits']); bc = pack(np.vectorize(k['enc'])(bv).astype(np.int64), k['bits'])
    img = Img()
    noise = rng.integers(0, 256, size=len(img.s), dtype=np.int64)
    # fill smem with exact-value garbage codes (decodable) so rival reads give different but finite values
    gcodes = np.vectorize(k['enc'])(rng.choice(VALS[kind], size=len(img.s) // eb)).astype(np.int64)
    img.s[:] = pack(gcodes.reshape(1, -1), k['bits']).astype(np.uint8).tobytes()
    sbo_a = 8 * S; sbo_b = sbo_b or 8 * S
    aaddr = kmaj(0, M, a_row, 1, 16, sbo_a, swz, 0)
    baddr = kmaj(HALF, N, b_row, 1, lbo_b, sbo_b, swz, bo)
    for r in range(M):
        for kb in range(a_row): img.s[int(aaddr[r, kb])] = int(ac[r, kb])
    for r in range(N):
        for kb in range(b_row): img.s[int(baddr[r, kb])] = int(bc[r, kb])
    Kc = 32 // eb; K = 64 // eb; NG = K // 4
    A = av[:, (a_kb // 32) * Kc:(a_kb // 32 + 1) * Kc]
    meta = rng.integers(0, 2 ** 32, size=(128, 256), dtype=np.uint64).astype(np.uint32)
    codes = rng.choice([0x4, 0x8, 0xc, 0x9, 0xd, 0xe], size=(M, NG)); ref = np.zeros((M, N))
    for m in range(M):
        for g in range(NG):
            c_, lane, nib = meta_loc(kind, 128, m, g, 0)
            w = int(meta[lane, c_]); meta[lane, c_] = (w & ~(0xf << 4 * nib)) | (int(codes[m, g]) << 4 * nib)
            cd = int(codes[m, g]); i0, i1 = min(cd & 3, 2), max(cd >> 2, 1)
            ref[m] += A[m, 2 * g] * bv[:, 4 * g + i0] + A[m, 2 * g + 1] * bv[:, 4 * g + i1]
    img.t[:, :] = meta
    riv = {}
    if swz == 6:
        # rival: B K-chunk 1 read from the next 32-B atom row position (start + (r//8)*SBO + 256 + (r%8)*32, swizzled) instead of + LBO
        dec = {int(c): v for v, c in zip(VALS[kind], np.vectorize(k['enc'])(VALS[kind]))}
        ne = b_row // eb; Bv2 = np.zeros((N, ne))
        for r in range(N):
            for e in range(ne):
                kb = e * eb
                ad_ = int(baddr[r, kb]) if kb < 32 else int(swz_phys(HALF + (r // 8) * sbo_b + (r % 8) * 32 + (kb % 32) + 256, 32, bo))
                code = img.s[ad_] if eb == 1 else (img.s[ad_] | (img.s[ad_ + 1] << 8))
                Bv2[r, e] = dec.get(code, np.nan)
        rr = np.zeros((M, N))
        for m in range(M):
            for g in range(NG):
                cd = int(codes[m, g]); i0, i1 = min(cd & 3, 2), max(cd >> 2, 1)
                rr[m] += A[m, 2 * g] * Bv2[:, 4 * g + i0] + A[m, 2 * g + 1] * Bv2[:, 4 * g + i1]
        riv['B chunk1 at next atom row (+256), LBO ignored'] = rr
    if swz == 4 and a_kb:
        riv['A start offset ignored'] = None
    cfg = cfg_sem(k['idf'](M, N, sparse=1), a_off=a_kb, a_desc=sdesc(16, sbo_a, swizzle=swz), b_off=HALF, b_desc=sdesc(lbo_b, sbo_b, base_off=bo, swizzle=swz), meta_rel=256, ncols=64)
    return dict(name=name, kind='sp1', spkind=kind, M=M, N=N, cfg=cfg, ref=ref, rivals={k_: v for k_, v in riv.items() if v is not None},
                dmap=[(0, l) for l in range(M)], isint=k['isint'], imgs=[img])
for kind, iid, func in (('bf16', 'S13', 'sem_h_ss'), ('e4m3', 'S14', 'sem_q_ss')):
    sp1_item(iid, func, [swz_cell(f'1CTA sparse {kind} 64B A+0', kind, 4), swz_cell(f'1CTA sparse {kind} 64B A+32', kind, 4, a_kb=32),
                         swz_cell(f'1CTA sparse {kind} 32B B LBO4096 SBO512', kind, 6, lbo_b=4096, sbo_b=512),
                         swz_cell(f'1CTA sparse {kind} 32B B LBO12288 SBO512 bo1', kind, 6, lbo_b=12288, sbo_b=512, bo=1)])

# =============== CORE 5: idesc bits 6/23/29 (dense, non-bf16) and block-scaled bits 3/6 ===============
def dense1(name, kind, extra=0):
    dc = CV.get(kind) or dense_case(rng, kind, 128, 64); CV[kind] = dc
    return dict(name=name, kind='dense1', spkind=kind, M=128, N=64, isint=KIND[kind]['isint'], ref=dc['ref'], rivals={},
                dmap=[(0, l) for l in range(128)], cfg=cfg_sem(dc['idesc'] | extra, a_desc=dc['ad'], b_desc=dc['bd'], ncols=64), imgs=dc['imgs'], bit=extra)
cells = []
for kind in ('tf32', 'f16'):
    cells += [dense1(f'1CTA dense {kind} M128 N64 control', kind)] + [dense1(f'1CTA dense {kind} M128 N64 idesc bit {b}', kind, 1 << b) for b in (6, 23, 29)]
sp1_item('C1', 'sem_h_ss', cells)
sp1_item('C3', 'sem_q_ss', [dense1('1CTA dense e4m3 M128 N64 control', 'e4m3')] + [dense1(f'1CTA dense e4m3 M128 N64 idesc bit {b}', 'e4m3', 1 << b) for b in (6, 23, 29)])
sp1_item('C4', 'sem_i_ss', [dense1('1CTA dense u8 M128 N64 control', 'u8')] + [dense1(f'1CTA dense u8 M128 N64 idesc bit {b}', 'u8', 1 << b) for b in (6, 23, 29)])
BSK = {'mxf8': dict(form='qs_ss', K=32, nblk=1, idf=lambda: idesc_bs(128, 64, 0, 0, 1), enc=e4m3_code, bits=8, ue8=True),
       'mxf4': dict(form='o2_ss', K=64, nblk=2, idf=lambda: idesc_bs(128, 64, 1, 1, 1), enc=e2m1_code, bits=4, ue8=True),
       'nvf4': dict(form='o4_ss', K=64, nblk=4, idf=lambda: idesc_bs(128, 64, 1, 1, 0), enc=e2m1_code, bits=4, ue8=False)}
def e4m3_val(c):
    s = -1.0 if c & 0x80 else 1.0; e = (c >> 3) & 0xf; m = c & 7
    return s * ((m / 8.0) * 2.0 ** -6 if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 7))
def bs_cells(kind):
    b = BSK[kind]; M, N, K = 128, 64, b['K']
    vals = [-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3] if kind != 'mxf8' else [-3, -2, -1, 0, 1, 2, 3]
    av = rng.choice(vals, size=(M, K)).astype(float); bv = rng.choice(vals, size=(N, K)).astype(float)
    ac = np.vectorize(b['enc'])(av).astype(np.int64); bc = np.vectorize(b['enc'])(bv).astype(np.int64)
    img = Img(); ad = place_km(img.s, 0, pack(ac, b['bits'])); bd = place_km(img.s, HALF, pack(bc, b['bits']))
    pool = [126, 127, 128] if b['ue8'] else [0x30, 0x38, 0x40]
    sfb_ = rng.choice(pool, size=(128, 128, 4))
    img.t[:, 128:256] = (sfb_[..., 0] | (sfb_[..., 1] << 8) | (sfb_[..., 2] << 16) | (sfb_[..., 3] << 24)).astype(np.uint32)
    sv = (lambda c: 2.0 ** (c - 127)) if b['ue8'] else e4m3_val
    def byte(l, c, j): return (int(img.t[l, c]) >> (8 * j)) & 0xff
    blk = K // b['nblk']; ref = np.zeros((M, N))
    for m in range(M):
        for n in range(N):
            s = 0.0
            for j in range(b['nblk']):
                sa = sv(byte(m, 128 + m // 32, j)); sb = sv(byte(32 * (m // 32) + n % 32, 192 + n // 32, j))
                s += sa * sb * float(av[m, j * blk:(j + 1) * blk] @ bv[n, j * blk:(j + 1) * blk])
            ref[m, n] = s
    # negative control: reference with all scales = 1
    ref1 = av @ bv.T
    out = []
    for bit in (None, 3, 6):
        out.append(dict(name=f'1CTA {kind} M128 N64 random SF ' + ('control' if bit is None else f'idesc bit {bit}'), kind='dense1', spkind=kind, M=128, N=64,
                        isint=False, ref=ref, rivals={'scales ignored (all 1)': ref1}, dmap=[(0, l) for l in range(128)],
                        cfg=cfg_sem(b['idf']() | ((1 << bit) if bit else 0), a_desc=ad, b_desc=bd, ncols=64), imgs=[img], bit=bit))
    return out
for kind, iid in (('mxf8', 'C5'), ('mxf4', 'C6'), ('nvf4', 'C7')):
    cs_ = bs_cells(kind)
    # share the one image
    for c_ in cs_[1:]: c_['imgs'] = []
    imgs = cs_[0]['imgs']
    for c_ in cs_: c_['cfg'][15] = 0
    add(iid, 'sem_' + BSK[kind]['form'], cs_, imgs)

# ---- summary + size check ----
tot = 0
for p in PLAN:
    it = item(p['func'], p['cfgs'], p['imgs'], p['timeout'])
    sz = len(json.dumps(it)); tot += sz
    print(f"{p['id']:4s} {p['func']:12s} cfgs {len(p['cfgs']):2d} imgs {len(p['imgs']):2d} {'RISKY' if p['risky'] else '     '} {sz / 1e6:.2f} MB  {p['cells'][0]['name']}")
print('items', len(PLAN), 'total payload MB', round(tot / 1e6, 2))
for p in PLAN:
    for c in p['cells']: c.pop('case', None)
pickle.dump(PLAN, open('<scratch>/tc5/x_p09_cg2desc_sparse/plan.pkl', 'wb'))
