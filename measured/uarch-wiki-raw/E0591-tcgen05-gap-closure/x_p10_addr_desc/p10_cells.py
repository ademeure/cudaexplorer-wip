# p10_cells: E0590 package p10_addr_desc -- TMEM address edge cases + smem-descriptor edge values.
# Instruments reused (cfg-only, no build): tc5_sem (sem_h_ss/h_ts/hws_ss/q_ss/q_ts/qs_ss/qs_ts/o4_ts),
# tc5x_sparse_1 (sem_i_ts), x_desc2 address-tag codecs (dlib/kcells/exp5 images).
# Every cell is a dict: name, item (group id), form, cfg, img, ana (analysis type), extra.  Items: one form each;
# 'iso' items hold exactly one risky cell.
import sys, os, json
HERE_P = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE_P)
from kcells import *
import exp5 as E5
from exp5 import fp_val, bits_at, RT, tmem_digit_img, base_img, rimg

def m1K(start, R, K, eb, sbo, bo=0):
    """mode-1 K-major law (E0589 2.1, x_desc2/exp7): 4-row atoms of 128-B rows, 4-row groups at SBO, 32-B granule XOR."""
    r = np.arange(R)[:, None]; kb = (np.arange(K) * eb)[None, :]
    a = start + (r // 4) * sbo + (r % 4) * 128 + kb
    return a ^ ((((a >> 7) - bo) & 3) << 5)

CELLS = []
def add(name, item, form, cfg, img, ana, **extra):
    CELLS.append(dict(name=name, item=item, form=form, cfg=cfg, img=img, ana=ana, extra=extra))

IA = img_atag16(256)          # bf16 tags + B identity (K-major none 128/256) at 48K
IA32 = img_atag32(256)        # tf32 tags + B identity
IB16 = img_btag16(128)        # bf16 tags + A identity at 0

# ---------------------------------------------------------------- f16 tags (c_format 0 cells)
_T16F = np.array([c for c in range(65536) if 1 <= ((c >> 10) & 0x1f) <= 30 and (c & 0x7fff) != 0x3c00], dtype=np.uint32)
T16F = _T16F[:SMEM // 2]
INV16F = np.full(65536, -1, dtype=np.int64); INV16F[T16F] = np.arange(len(T16F))
def img_atag16f(N=256):
    img = Img(); img.s[:] = T16F.astype('<u2').tobytes()
    zero_region(img.s, B_OFF, B_OFF + N * 32)
    put_elems(img.s, kmaj(B_OFF, N, 16, 2, 128, 256), ident_codes(N, 16, 0x3c00), 2)
    return img
def dec16f(dw):
    dw = np.asarray(dw, dtype=np.uint32)
    idx = INV16F[dw & 0xffff]
    out = np.where(((dw >> 16) == 0) & (idx >= 0), idx * 2, -1)
    out = np.where(dw == SENT, -4, out)
    return out
IAF = img_atag16f(256)

# ---------------------------------------------------------------- random small-value images (equivalence cells)
rng = np.random.default_rng(1010)
def bf16_small(n):
    v = rng.integers(-8, 9, size=n) / 4.0
    return np.array([bf16_code(x) for x in v], dtype=np.int64)
E4SAFE = np.array([c for c in range(256) if ((c >> 3) & 0xf) not in (0, 15) and 4 <= ((c >> 3) & 0xf) <= 10], dtype=np.int64)
def img_rand_bf16(A_tmem=False):
    img = Img()
    s = np.frombuffer(bytes(img.s), dtype=np.uint16).copy()
    s[:] = bf16_small(len(s)).astype(np.uint16)
    img.s[:] = s.tobytes()
    if A_tmem:
        lo = bf16_small(128 * 64); hi = bf16_small(128 * 64)
        img.t[:, :64] = (lo | (hi << 16)).reshape(128, 64).astype(np.uint32)
    return img
def img_rand_e4(sf_cols=None):
    img = Img()
    img.s[:] = E4SAFE[rng.integers(0, len(E4SAFE), size=SMEM)].astype(np.uint8).tobytes()
    b = E4SAFE[rng.integers(0, len(E4SAFE), size=(128, 64, 4))]
    img.t[:, :64] = (b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)).astype(np.uint32)
    if sf_cols is not None:      # ue8m0 codes 0x7c..0x82 in image cols [sf_cols)
        c0, c1 = sf_cols
        b = rng.integers(0x7c, 0x83, size=(128, c1 - c0, 4))
        img.t[:, c0:c1] = (b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)).astype(np.uint32)
    return img
def clone(img):
    n = Img(); n.s[:] = img.s; n.t[:] = img.t; return n

# ================================================================ CORE 3: TMEM addresses
# (1) D column bits >= 9 (SS bf16 M128 N64, A tags): masked -> values at col 64.., honoured -> 700/other
for bit in (9, 15):
    d = (1 << bit) + 64
    cfg = sem_cfg(idesc_dense(128, 64), a_off=0, a_desc=(DLO, DHI), b_off=B_OFF, b_desc=(DLO, DHI), d_rel=d, ncols=256)
    add(f'C3.1 D col bit{bit} (d_rel {d:#x}) SS bf16 M128 N64', f'iso_dbit{bit}', 'h_ss', cfg, IA, 'dcol_mask', dcol=d, low=64, N=64)
# (2) crossing 512 vs start>=480: D cols 480..511 (N32) and 504..511 (N8)
for dc, N in ((480, 32),):
    cfg = sem_cfg(idesc_dense(128, N), a_off=0, a_desc=(DLO, DHI), b_off=B_OFF, b_desc=(DLO, DHI), d_rel=dc, ncols=256)
    add(f'C3.2 D cols {dc}..{dc+N-1} SS bf16 M128 N{N}', f'iso_cross{dc}', 'h_ss', cfg, IA, 'trap_only', dc=dc, N=N)
# (3) D alignment: +1 trap probes (c_format 0 / sparse / block-scaled) and +2 value cells (ctrl vs test, same data)
IDF = idesc_dense(128, 32, 0, 0, 0)                       # f16 in, F16 accumulate
IDSP = idesc_dense(128, 32, sparse=1)                      # bf16 sparse, selector 0
IDBS = idesc_bs(128, 32, 0, 0, 1)                         # mxf8 (e4m3, ue8m0)
IRB = img_rand_bf16(); IRQ = img_rand_e4(sf_cols=(128, 256))
add('C3.3 D col+1 c_format0 f16 SS M128 N32', 'iso_d1_cf0', 'h_ss',
    sem_cfg(IDF, a_off=0, a_desc=(DLO, DHI), b_off=B_OFF, b_desc=(DLO, DHI), d_rel=1, ncols=64), IAF, 'trap_only')
add('C3.3 D col+1 sparse bf16 SS M128 N32', 'iso_d1_sp', 'h_ss',
    sem_cfg(IDSP, a_off=0, a_desc=(DLO, DHI), b_off=B_OFF, b_desc=sdesc(128, 512), d_rel=1, meta_rel=256 + 32, ncols=64), IRB, 'trap_only')
add('C3.3 D col+1 mxf8 SS M128 N32', 'iso_d1_bs', 'qs_ss',
    sem_cfg(IDBS, a_off=0, a_desc=(DLO, DHI), b_off=B_OFF, b_desc=(DLO, DHI), d_rel=1, sfa_rel=384, sfb_rel=448, ncols=64), IRQ, 'trap_only')
for dc in (0, 2):
    add(f'C3.3 D col+{dc} c_format0 f16 SS M128 N32 (f16 tags)', 'g_hss_val', 'h_ss',
        sem_cfg(IDF, a_off=0, a_desc=(DLO, DHI), b_off=B_OFF, b_desc=(DLO, DHI), d_rel=dc, ncols=64), IAF, 'f16tag', dc=dc, N=32)
for dc in (0, 2):
    add(f'C3.3 D col+{dc} sparse bf16 SS M128 N32', 'g_hss_val', 'h_ss',
        sem_cfg(IDSP, a_off=0, a_desc=(DLO, DHI), b_off=B_OFF, b_desc=sdesc(128, 512), d_rel=dc, meta_rel=256 + 32, ncols=64), IRB,
        'shift_eq', dc=dc, N=32, ref='C3.3 D col+0 sparse bf16 SS M128 N32')
for dc in (0, 2):
    add(f'C3.3 D col+{dc} mxf8 SS M128 N32', 'g_qsss', 'qs_ss',
        sem_cfg(IDBS, a_off=0, a_desc=(DLO, DHI), b_off=B_OFF, b_desc=(DLO, DHI), d_rel=dc, sfa_rel=384, sfb_rel=448, ncols=64), IRQ,
        'shift_eq', dc=dc, N=32, ref='C3.3 D col+0 mxf8 SS M128 N32')

# (4) TS-A lane offsets for tf32 / e4m3 / u8 / mxf8: lane +32 value cells (tags decode the lane read), lane +16 trap probes
IT = E5.cells[0]['imgs'][0]                  # tf32 TMEM tags (lane*64+col), B identity tf32
IE4 = [tmem_digit_img('e4', 0), tmem_digit_img('e4', 1)]
IU8 = [tmem_digit_img('u8', 0), tmem_digit_img('u8', 1)]
IQS = [tmem_digit_img('e4', 0, 0x7f), tmem_digit_img('e4', 1, 0x7f)]
TSK = {'tf32': ('h_ts', idesc_dense(128, 32, 1, 2, 2), [IT], 'tf32'),
       'e4m3': ('q_ts', idesc_dense(128, 32, 1, 0, 0), IE4, 'e4'),
       'u8': ('i_ts', idesc_dense(128, 32, 2, 0, 0), IU8, 'u8'),
       'mxf8': ('qs_ts', idesc_bs(128, 32, 0, 0, 1), IQS, 'e4')}
def ts_cell(name, item, kind, a_rel, d_rel=0, M=128):
    form, idesc, imgs, dec = TSK[kind]
    if M != 128: idesc = (idesc & ~(0x1f << 24)) | ((M >> 4) << 24)
    for j, im in enumerate(imgs):
        cfg = sem_cfg(idesc, a_off=0, a_desc=(DLO, DHI), b_off=B_OFF, b_desc=(DLO, DHI), a_tmem_rel=a_rel, d_rel=d_rel, ncols=32)
        add(name + (f' [digit {j}]' if len(imgs) > 1 else ''), item, form, cfg, im, 'tstag', kind=kind, dec=dec, digit=j,
            ndig=len(imgs), a_rel=a_rel, d_rel=d_rel, M=M, base=name)
for kind in ('tf32', 'e4m3', 'u8', 'mxf8'):
    ts_cell(f'C3.4 TS {kind} M128 a_lane+32', f'g_ts_{TSK[kind][0]}', kind, 256 | (32 << 16))
    ts_cell(f'C3.4 TS {kind} M128 a_lane+0 (ctrl)', f'g_ts_{TSK[kind][0]}', kind, 256)
for kind in ('tf32', 'e4m3', 'mxf8'):
    form, idesc, imgs, dec = TSK[kind]
    cfg = sem_cfg(idesc, a_off=0, a_desc=(DLO, DHI), b_off=B_OFF, b_desc=(DLO, DHI), a_tmem_rel=256 | (16 << 16), ncols=32)
    add(f'C3.4 TS {kind} M128 a_lane+16', f'iso_tslane16_{kind}', form, cfg, imgs[0], 'trap_only')
# (5) TS-A column +2 for u8 and mxf8 (trap side); if it runs the tags show what was read
for kind in ('u8', 'mxf8'):
    form, idesc, imgs, dec = TSK[kind]
    cfg = sem_cfg(idesc, a_off=0, a_desc=(DLO, DHI), b_off=B_OFF, b_desc=(DLO, DHI), a_tmem_rel=258, ncols=32)
    add(f'C3.5 TS {kind} M128 a_col+2', f'iso_tscol2_{kind}', form, cfg, imgs[0], 'tstag1', kind=kind, dec=dec, a_rel=258)

# (6) metadata offsets under TS and .ws, SF offsets under TS: reference-equivalence design (no model needed)
#   sparse bf16 TS M128 N32: A (compressed) = image cols 0..7 (rel 256..263); metadata at rel 288 (image col 32)
IMB = img_rand_bf16(A_tmem=True)
def meta_words(n):
    return rng.integers(0, 2 ** 32, size=n, dtype=np.uint64).astype(np.uint32)
IMB.t[:, 32] = meta_words(128); IMB.t[:, 33] = meta_words(128); IMB.t[:, 34] = meta_words(128); IMB.t[:, 35] = meta_words(128)
IMB_Y = clone(IMB); IMB_Y.t[:, 32] = IMB.t[:, 34]                 # what 'meta+2 used as given' reads
IMB_R = clone(IMB); IMB_R.t[:, 32] = np.roll(IMB.t[:, 32], -32)   # lane m holds lane m+32's word ('lane+32 honoured')
def sp_ts_cfg(meta, idesc=IDSP):
    return sem_cfg(idesc, a_off=0, a_desc=(DLO, DHI), b_off=B_OFF, b_desc=sdesc(128, 512), a_tmem_rel=256, meta_rel=meta, ncols=32)
G = 'g_hts_meta'
add('C3.6 TSsp meta 288 img X (ref X)', G, 'h_ts', sp_ts_cfg(288), IMB, 'eq')
add('C3.6 TSsp meta 288 img Y (ref Y = col 290 content)', G, 'h_ts', sp_ts_cfg(288), IMB_Y, 'eq')
add('C3.6 TSsp meta 290 img X (test col+2)', G, 'h_ts', sp_ts_cfg(290), IMB, 'eq_test', law='C3.6 TSsp meta 288 img Y (ref Y = col 290 content)',
    rivals=['C3.6 TSsp meta 288 img X (ref X)'])
add('C3.6 TSsp meta 288 img R (ref lane-rolled)', G, 'h_ts', sp_ts_cfg(288), IMB_R, 'eq')
add('C3.6 TSsp meta 288|lane32 img X (test lane+32)', G, 'h_ts', sp_ts_cfg(288 | (32 << 16)), IMB, 'eq_test',
    law='C3.6 TSsp meta 288 img X (ref X)', rivals=['C3.6 TSsp meta 288 img R (ref lane-rolled)'])
# tf32 TS A-lane +32 lives in the same h_ts form: keep it with the meta cells (both expected to run)
for c in CELLS:
    if c['item'] == 'g_ts_h_ts': c['item'] = G
#   sparse bf16 .ws M128 N64 (SS): metadata rel 288 / 290
def sp_ws_cfg(meta):
    return sem_cfg(idesc_dense(128, 64, sparse=1), a_off=0, a_desc=(DLO, DHI), b_off=B_OFF, b_desc=sdesc(128, 512), meta_rel=meta, ncols=64)
G = 'g_hws_meta'
add('C3.6 WSsp meta 288 img X (ref X)', G, 'hws_ss', sp_ws_cfg(288), IMB, 'eq')
add('C3.6 WSsp meta 288 img Y (ref Y)', G, 'hws_ss', sp_ws_cfg(288), IMB_Y, 'eq')
add('C3.6 WSsp meta 290 img X (test col+2)', G, 'hws_ss', sp_ws_cfg(290), IMB, 'eq_test', law='C3.6 WSsp meta 288 img Y (ref Y)',
    rivals=['C3.6 WSsp meta 288 img X (ref X)'])
add('C3.6 WSsp meta 288 img R (ref lane-rolled)', G, 'hws_ss', sp_ws_cfg(288), IMB_R, 'eq')
add('C3.6 WSsp meta 288|lane32 img X (test lane+32)', G, 'hws_ss', sp_ws_cfg(288 | (32 << 16)), IMB, 'eq_test',
    law='C3.6 WSsp meta 288 img X (ref X)', rivals=['C3.6 WSsp meta 288 img R (ref lane-rolled)'])
#   SF under TS (mxf8 qs_ts M128 N32): A in TMEM image cols 0..7 (random e4m3), SFA rel 384 (img col 128..131), SFB rel 448 (img col 192)
ISF = img_rand_e4(sf_cols=(128, 256))
ISF_A2 = clone(ISF); ISF_A2.t[:, 128:132] = ISF.t[:, 130:134]
ISF_AR = clone(ISF); ISF_AR.t[:, 128:132] = np.roll(ISF.t[:, 128:132], -32, axis=0)
ISF_B2 = clone(ISF); ISF_B2.t[:, 192] = ISF.t[:, 194]
ISF_BR = clone(ISF); ISF_BR.t[:, 192] = np.roll(ISF.t[:, 192], -32)
def sf_ts_cfg(sfa, sfb):
    return sem_cfg(IDBS, a_off=0, a_desc=(DLO, DHI), b_off=B_OFF, b_desc=(DLO, DHI), a_tmem_rel=256, sfa_rel=sfa, sfb_rel=sfb, ncols=32)
G = 'g_ts_qs_ts'
add('C3.6 TSsf ref X', G, 'qs_ts', sf_ts_cfg(384, 448), ISF, 'eq')
add('C3.6 TSsf ref SFA+2 content', G, 'qs_ts', sf_ts_cfg(384, 448), ISF_A2, 'eq')
add('C3.6 TSsf test SFA col+2', G, 'qs_ts', sf_ts_cfg(386, 448), ISF, 'eq_test', law='C3.6 TSsf ref SFA+2 content', rivals=['C3.6 TSsf ref X'])
add('C3.6 TSsf ref SFA lane-rolled', G, 'qs_ts', sf_ts_cfg(384, 448), ISF_AR, 'eq')
add('C3.6 TSsf test SFA lane+32', G, 'qs_ts', sf_ts_cfg(384 | (32 << 16), 448), ISF, 'eq_test', law='C3.6 TSsf ref X',
    rivals=['C3.6 TSsf ref SFA lane-rolled'])
add('C3.6 TSsf ref SFB+2 content', G, 'qs_ts', sf_ts_cfg(384, 448), ISF_B2, 'eq')
add('C3.6 TSsf test SFB col+2', G, 'qs_ts', sf_ts_cfg(384, 450), ISF, 'eq_test', law='C3.6 TSsf ref SFB+2 content', rivals=['C3.6 TSsf ref X'])
add('C3.6 TSsf ref SFB lane-rolled', G, 'qs_ts', sf_ts_cfg(384, 448), ISF_BR, 'eq')
add('C3.6 TSsf test SFB lane+32', G, 'qs_ts', sf_ts_cfg(384, 448 | (32 << 16)), ISF, 'eq_test', law='C3.6 TSsf ref X',
    rivals=['C3.6 TSsf ref SFB lane-rolled'])
# (7) SF alignment granularity under TS: SFA col+1 trap probe
add('C3.7 TSsf SFA col+1 (mxf8 qs_ts)', 'iso_tssfa1', 'qs_ts', sf_ts_cfg(385, 448), ISF, 'trap_only')
# (8) fp6 (e3m2) TS-A at M=64 (random bytes; byte container, low 6 bits) -- with the q_ts lane cells
add('C3.8 TS e3m2 (q_ts) M64', 'g_ts_q_ts', 'q_ts', sem_cfg(idesc_dense(64, 32, 1, 4, 0), a_off=0, a_desc=(DLO, DHI), b_off=B_OFF,
    b_desc=(DLO, DHI), a_tmem_rel=256, ncols=32), rimg('e4'), 'fp6ts', fmt='e3m2', M=64)

# ================================================================ CORE 4: smem descriptor
G = 'g_desc'
def acell(name, item, swz, start, lbo, sbo, model, rivals, dsc, kind='bf16', M=128, N=32, img=None, idesc=None, mn=False):
    c = cellA(name, swz, start, lbo, sbo, img=img or (IA if kind == 'bf16' else IA32), kind=kind, dsc=dsc, model=model, rivals=rivals,
              M=M, N=N, idesc=idesc, mn=mn, lane_map=np.array([lane_of_row(M, m) for m in range(M)]))
    add(name, item, 'h_ss', c.cfg, c.img, 'tagcell', cell=c)
# (1) LBO > 32768 (A, K-major none) and SBO > 6144 (B N=16, K-major none)
for lbo in (36880, 65536, 81920):
    acell(f'C4.1 A K none LBO={lbo} SBO=256', G, 0, 0, lbo, 256, kmaj(0, 128, 16, 2, lbo, 256),
          {'lbo_mod32768': kmaj(0, 128, 16, 2, lbo % 32768, 256), 'lbo_mod65536': kmaj(0, 128, 16, 2, lbo % 65536, 256),
           'dense_lbo128': kmaj(0, 128, 16, 2, 128, 256)}, desc(lbo, 256))
for sbo in (12304, 32768, 65536):
    st = 8192
    c = cellB(f'C4.1 B K none N16 LBO=128 SBO={sbo}', 0, st, 128, sbo, N=16, img=IB16, dsc=desc(128, sbo),
              rivals={'sbo_mod32768': kmaj(st, 16, 16, 2, 128, sbo % 32768), 'sbo_mod16384': kmaj(st, 16, 16, 2, 128, sbo % 16384),
                      'sbo_capped6144': kmaj(st, 16, 16, 2, 128, min(sbo, 6144)), 'dense_sbo256': kmaj(st, 16, 16, 2, 128, 256)})
    add(c.name, G, 'h_ss', c.cfg, c.img, 'tagcell', cell=c)
# (1b) field-width wrap: LBO field max 0x3fff0 (262128 B); start 1024: chunk 1 at start+262128 (= start-16 mod 2^18)
acell('C4.1 A K none LBO=0x3fff0 start=1024 (wrap)', 'iso_lbowrap', 0, 1024, 262128, 256, kmaj(1024, 128, 16, 2, -16, 256),
      {'chunk1_at_start': kmaj(1024, 128, 16, 2, 0, 256)}, desc(262128, 256))
# (2) mode 1 with M=64 K-major (tf32) and with sub-byte K-major (e2m1 under kind::f8f6f4)
acell('C4.2 M1 A K tf32 M64 (128,1024)', 'iso_m1_m64', 2, 0, 128, 1024, m1K(0, 64, 8, 4, 1024), {'sw128_16B': kmaj(0, 64, 8, 4, 128, 1024, 2)},
      desc(128, 1024, 1), kind='tf32', M=64, idesc=idesc_dense(64, 32, 1, 2, 2))
IFP4 = base_img('e4')            # B identity e4m3 (K=32) at 48K; A region random bytes
IFP4.s[:B_OFF] = rng.integers(0, 256, size=B_OFF, dtype=np.uint8).tobytes()
add('C4.2 M1 A K e2m1 (q_ss f8f6f4) M128 N32 (128,1024)', 'iso_m1_fp4', 'q_ss',
    sem_cfg(idesc_dense(128, 32, 1, 5, 0), a_off=0, a_desc=desc(128, 1024, 1), b_off=B_OFF, b_desc=(DLO, DHI), ncols=32), IFP4, 'm1fp4')
# (3) mode-1 SBO alignment: 48 and 80 (odd multiples of 16 >= 32); 64 control
for sbo, it in ((48, 'iso_m1_sbo48'), (80, 'iso_m1_sbo80'), (64, G)):
    acell(f'C4.3 M1 A K tf32 (128,{sbo})', it, 2, 0, 128, sbo, m1K(0, 128, 8, 4, sbo),
          {'sbo_floor32': m1K(0, 128, 8, 4, sbo & ~31), 'sbo_ceil32': m1K(0, 128, 8, 4, (sbo + 31) & ~31),
           'sbo_dense512': m1K(0, 128, 8, 4, 512)}, desc(128, sbo, 1), kind='tf32')
# (4) reserved bits jointly set (lo 14,15,30,31; hi 46,47 (version=3), 48, 53..60) on one operand
RLO = (1 << 14) | (1 << 15) | (1 << 30) | (1 << 31); RHI = (1 << 16) | (0xff << 21)
G4 = 'g_resv'
for tag, swz, lbo, sbo, kind, mn in (('64B K bf16', 4, 0, 512, 'bf16', False), ('32B K bf16', 6, 0, 256, 'bf16', False),
                                     ('none MN bf16', 0, 2048, 128, 'bf16', True), ('128B K tf32', 2, 0, 1024, 'tf32', False),
                                     ('64B MN bf16', 4, 4096, 512, 'bf16', True)):
    eb, K = (2, 16) if kind == 'bf16' else (4, 8)
    fn = mnmaj if mn else kmaj
    model = fn(0, 128, K, eb, lbo, sbo, swz)
    for rv, dsc in (('clean', desc(lbo, sbo, swz)), ('reserved', desc(lbo, sbo, swz, version=3, lo_or=RLO, hi_or=RHI)),
                    ('lbo_mode1', desc(lbo, sbo, swz, lbo_mode=1))):
        acell(f'C4.4 {tag} ({lbo},{sbo}) {rv}', G4, swz, 0, lbo, sbo, model, {'no_swizzle': fn(0, 128, K, eb, lbo, sbo, 0)} if swz else
              {'kmajor': kmaj(0, 128, K, eb, lbo, sbo)}, dsc, kind=kind, mn=mn)
# (5) K-block start advance as a law: K-major none start + 2*LBO*j; MN-major none start + 2*LBO*j; MN-major 128B start + 2*SBO*j
for j in (1, 2, 3):
    full = kmaj(0, 128, 64, 2, 2048, 128)
    acell(f'C4.5 K none (2048,128) Kblk j={j} start=+{4096*j}', G, 0, 4096 * j, 2048, 128, full[:, 16 * j:16 * j + 16],
          {'start+LBO*j': kmaj(2048 * j, 128, 16, 2, 2048, 128), 'start+32j': kmaj(32 * j, 128, 16, 2, 2048, 128)}, desc(2048, 128))
    fullm = mnmaj(0, 128, 64, 2, 2048, 128)
    acell(f'C4.5 MN none (2048,128) Kblk j={j} start=+{4096*j}', G, 0, 4096 * j, 2048, 128, fullm[:, 16 * j:16 * j + 16],
          {'start+LBO*j': mnmaj(2048 * j, 128, 16, 2, 2048, 128), 'start+SBO*2j': mnmaj(256 * j, 128, 16, 2, 2048, 128)}, desc(2048, 128), mn=True)
    fulls = mnmaj(0, 128, 64, 2, 8192, 1024, 2)
    acell(f'C4.5 MN 128B (8192,1024) Kblk j={j} start=+{2048*j}', G, 2, 2048 * j, 8192, 1024, fulls[:, 16 * j:16 * j + 16],
          {'start+SBO*j': mnmaj(1024 * j, 128, 16, 2, 8192, 1024, 2), 'start_ignored': mnmaj(0, 128, 16, 2, 8192, 1024, 2)}, desc(8192, 1024, 2), mn=True)

def items_plan():
    """group CELLS by item id preserving order -> list of (item_id, form, [cells])."""
    order = []; byid = {}
    for c in CELLS:
        if c['item'] not in byid: byid[c['item']] = []; order.append(c['item'])
        byid[c['item']].append(c)
    out = []
    for i in order:
        forms = {c['form'] for c in byid[i]}
        assert len(forms) == 1, (i, forms)
        out.append((i, forms.pop(), byid[i]))
    return out
