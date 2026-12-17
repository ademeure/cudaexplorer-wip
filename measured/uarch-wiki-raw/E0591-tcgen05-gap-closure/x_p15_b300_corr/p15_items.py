"""p15_items.py (E0590 package p15_b300_corr, B300): build EVERY GPU cell of the package as KernelBox items, validate on CPU,
write the pre-registered predictions (predictions.json) and the item list (items.pkl). p15_submit.py submits them in ONE batch.

Sections (section key = first field of each item meta):
 C1  cta_group::2 two-rank 128x256 sentinel gate (x_cg2b instrument rebuilt for sm_103a = tc5x_p15_b300_corr_1, gen_cg2b103.py):
     K=64 M=128 SS/TS with W = N/2 (and the device-side negative control W = N), K=96 M=256 SS/TS N 64/128/256,
     K=96 TS M=128 (risky, one per item), K=96 TS M=256 N 16/32/48 (risky, one per item). Single-MMA latency = 'short' section.
 C3  K=96 semantics on tc5x_b300_10 (x_b300/sem103b.cu, cfg-only):
     FF  full-footprint random-data dumps nvf4/mxf4 x SS/TS x N 8/32/128/256 x (K=96, K=64 control) -- exact CPU model;
     OR  nvf4 SFB scale-tile offset O (a-priori test of O = 4*ceil(G/4)) at N 32/96/160/224 + bounded N 192 (+ in-sample 64/128/256),
         16-column SFB code window (zeros outside) so every decode is exact, not mod 16;
     AL  SF TMEM address alignment: sfb_rel 381/382/385/386/388/392/400 and sfa_rel 386 (one per item), 31-column code window,
         + aligned controls sfb=384 / sfa=384 inside an OR item.
 C5  sm_103a hazards on the tc5x_b300_2 timing harness: E0 unedited bf16 control; E1 UTCIMMA (bit 72 on every UTCHMMA of mma_h_ss)
     with s8/u8 idescs and a wrong-expect negative control; E2 bit 11 on UTCHMMA (decodes UTCQMMA ... tmem[URZ]); E3 bit 11 on
     UTCOMMA.BLOCK16 (decodes UTCQMMA ... tmem[UR26]). One edited cell set per item, 3 s timeouts."""
import sys, os, json, pickle, base64, math, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, HERE)
from kbrun import item, seed_u32
import cg2blib as CB
from cfglib import cfg as cfg16, idesc_dense, idesc_bs, f32bits
from kinds import KINDS
sys.path.insert(0, os.path.join(HERE, 'sem'))
os.environ['SEM_ART'] = 'tc5x_b300_10'
import semrun as SR
from bslib import Img, sem_item, sem_cfg, idesc_bsx, place_fast, DESC, SENT, ONE as SFONE, e4m3_val, KIND

b64 = lambda fn: base64.b64encode(open(os.path.join(HERE, fn), 'rb').read()).decode()
CUB_CG2 = b64('tc5x_p15_b300_corr_1_patched.cubin')
SR._CUB['c'] = b64('tc5x_b300_10_patched.cubin')
CUB_T = b64('tc5x_b300_2_patched.cubin')
CUB_E = {k: b64(f'edit_{k}.cubin') for k in ('imma', 'h_b11', 'o4_b11')}

ITEMS, METAS, PRED = [], [], {}
def add(it, meta): ITEMS.append(it); METAS.append(meta)

# ------------------------------------------------------------------ C1: cta_group::2 ------------------------------------------
def c1cell(kind, M, N, ts=False, k96=False, W=None, tag=''):
    base, idf, fill, fsf, exp, isint, bs = KINDS[kind]
    idw = idf(M, N) | ((1 << 31) if k96 else 0)
    e = exp * (1.5 if k96 else 1.0)
    form, fills, meta, row = CB.cell(kind, M, N, ts=ts, idesc=idw, expect=e, W=W, tag=tag)
    meta.update(k96=k96, K=(96 if k96 else 64), idesc='0x%08x' % idw)
    return form, fills, meta, row

def c1item(cells, timeout):
    form, fills = cells[0][0], cells[0][1]
    assert all(c[0] == form and c[1] == fills for c in cells)
    it = item(CUB_CG2, 'cg2b_' + form, [w for c in cells for w in c[3]], len(cells), list(fills), grid=148, timeout=timeout,
              res_words=256 * len(cells) * CB.NCL, dump_words=128 * len(cells) * CB.NCL)
    add(it, ('C1', [(c[2], c[3]) for c in cells]))

for kind in ('nvf4', 'mxf4'):
    # SS: K=64 M=128 (gate W=N/2, + device negative control W=N at N=64), K=96 M=256
    c1item([c1cell(kind, 128, 64), c1cell(kind, 128, 256), c1cell(kind, 128, 64, W=64, tag='negctl_W=N'),
            c1cell(kind, 256, 64, k96=True), c1cell(kind, 256, 128, k96=True), c1cell(kind, 256, 256, k96=True)], 20.0)
    # TS: K=64 M=128 (W=N/2), K=96 M=256
    c1item([c1cell(kind, 128, 64, ts=True), c1cell(kind, 128, 256, ts=True),
            c1cell(kind, 256, 64, ts=True, k96=True), c1cell(kind, 256, 128, ts=True, k96=True), c1cell(kind, 256, 256, ts=True, k96=True)], 20.0)
for kind in ('nvf4', 'mxf4'):
    for N in (64, 256): c1item([c1cell(kind, 128, N, ts=True, k96=True, tag='risky_ts_m128_k96')], 4.0)
    for N in (16, 32, 48): c1item([c1cell(kind, 256, N, ts=True, k96=True, tag='risky_ts_n_lt_64_k96')], 4.0)

# C1 predictions (CPU-side): gate counts
for sec, cells in [m for m in METAS if m[0] == 'C1']:
    for meta, row in cells:
        key = f"C1 {meta['form']} {meta['kind']} K{meta['K']} M{meta['M']} N{meta['N']} {meta['tag']}".strip()
        Wtrue = meta['N'] // 2 if meta['M'] == 128 else meta['N']
        bad_val = 128 * (meta['W'] - Wtrue) * CB.NCL if meta['W'] > Wtrue else 0
        PRED[key] = dict(bad_val_per_rank=bad_val, bad_sent_per_rank=0, nmma_host=CB.host_nmma(meta)[0],
                         value_per_mma=meta['exp'], law='M128 2-CTA D = N/2 columns x 128 lanes per CTA; M256 = N columns', W=meta['W'])

# ------------------------------------------------------------------ C3: K=96 semantics --------------------------------------
rng = np.random.default_rng(590015)
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float64)
def elems(rowbytes):  # [R, nbytes] -> [R, 2*nbytes] e2m1 values, low nibble first (the order cancels: A and B share it)
    lo = E2M1[rowbytes & 15]; hi = E2M1[rowbytes >> 4]
    out = np.empty((rowbytes.shape[0], rowbytes.shape[1] * 2)); out[:, 0::2] = lo; out[:, 1::2] = hi
    return out

def sem_add(form, tests, timeout):
    cfgs = [t['cfg'][:15] + [i] for i, t in enumerate(tests)]
    it = sem_item(form, cfgs, [t['img'] for t in tests], timeout=timeout)
    add(it, ('C3', [dict((k, v) for k, v in t.items() if k not in ('img',)) for t in tests]))

# FF: full footprint, random A/B, uniform scale 1.0 over every SF column
FF_EXPECT = {}
for kind in ('nvf4', 'mxf4'):
    k = KIND[kind]
    for ts in (False, True):
        form = k['form'].replace('_ss', '_ts' if ts else '_ss')
        tests = []
        for N in (8, 32, 128, 256):
            A = rng.integers(0, 256, (128, 48), dtype=np.uint8); B = rng.integers(0, 256, (N, 48), dtype=np.uint8)
            Asm = rng.integers(0, 256, (128, 48), dtype=np.uint8) if ts else A      # TS: smem holds a DIFFERENT A (decoy)
            for ks in (1, 0):
                img = Img()
                place_fast(img, 0, Asm); place_fast(img, 48 * 1024, B)
                img.t[:, 128:256] = SFONE[k['sf']] * 0x01010101
                if ts:
                    img.t[:, 0:12] = A.reshape(128, 12, 4).astype(np.uint32) @ np.array([1, 1 << 8, 1 << 16, 1 << 24], np.uint32)
                cfg = sem_cfg(idesc_bsx(128, N, k['af'], k['bf'], k['sf'], k_size=ks), a_desc=DESC, b_desc=DESC, sfa_rel=384, sfb_rel=448,
                              a_tmem_rel=256)
                if ts: cfg[1] = 0x80000000
                K = 96 if ks else 64
                ea, eb = elems(A), elems(B)
                exp96 = (ea[:, :96] @ eb[:, :96].T).astype(np.float32); exp64 = (ea[:, :64] @ eb[:, :64].T).astype(np.float32)
                name = f'FF {kind} {"TS" if ts else "SS"} N={N} K={K}'
                FF_EXPECT[name] = dict(exp=(exp96 if ks else exp64), rival=(exp64 if ks else exp96), N=N)
                if ts:   # decoy rival: what D would be if A were read from smem
                    FF_EXPECT[name]['decoy'] = (elems(Asm)[:, :K] @ eb[:, :K].T).astype(np.float32)
                tests.append(dict(exp='FF', name=name, kind=kind, N=N, K=K, ts=ts, form=form, cfg=cfg, img=img))
        sem_add(form, tests, 8.0)
# CPU validation of FF: the K=96 and K=64 models must differ almost everywhere (so the test can fail)
for name, e in FF_EXPECT.items():
    diff = int(np.sum(e['exp'] != e['rival'])); n = e['exp'].size
    assert diff > 0.8 * n, (name, diff, n)
    assert np.all(np.abs(e['exp']) < 4000) and np.all(e['exp'] * 4 == np.round(e['exp'] * 4))
    PRED[name] = dict(model='D[m][n] = sum_{k<K} a(m,k) b(n,k) (exact, scales 1.0); cols [N,256) keep sentinel 0x7fc0dead on all 128 lanes',
                      cells_differing_from_rival_K=diff, cells=n)

# OR: nvf4 K=96 SFB second-tile offset
def O_rule(N): G = math.ceil(N / 32); return 4 * math.ceil(G / 4)
def sfb_window_img(w0, ncols, sfa_one=(224, 240)):
    t = np.zeros((128, 256), np.uint32)
    for c in range(ncols):
        t[:, w0 - 256 + c] = sum(((1 + 4 * c + b) & 0xff) << (8 * b) for b in range(4))
    t[:, sfa_one[0]:sfa_one[1]] = SFONE[0] * 0x01010101
    return t
kn = KIND['nvf4']
def or_test(N, s, sfb_rel=384, win=(384, 16), sfa_probe=False, sfa_rel=480, tag='OR'):
    img = Img()
    if sfa_probe:   # A one-hot block s, B ones; SFA = code window, SFB = 1.0 at rel 480..495
        A = np.zeros((128, 48), np.uint8); A[:, s * 8:(s + 1) * 8] = 0x22; B = np.full((N, 48), 0x22, np.uint8)
    else:
        A = np.full((128, 48), 0x22, np.uint8); B = np.zeros((N, 48), np.uint8); B[:, s * 8:(s + 1) * 8] = 0x22
    place_fast(img, 0, A); place_fast(img, 48 * 1024, B)
    img.t[:] = sfb_window_img(win[0], win[1])
    cfg = sem_cfg(idesc_bsx(128, N, kn['af'], kn['bf'], 0, k_size=1), a_desc=DESC, b_desc=DESC, sfa_rel=sfa_rel, sfb_rel=sfb_rel)
    return dict(exp=tag, name=f'{tag} nvf4 K96 N={N} s={s} ' + (f'sfa={sfa_rel}' if sfa_probe else f'sfb={sfb_rel}'), kind='nvf4', N=N, s=s,
                sfb_rel=sfb_rel, sfa_rel=sfa_rel, sfa_probe=sfa_probe, win=list(win), form='o4_ss', cfg=cfg, img=img)
def or_pred(N, s):
    g = np.arange(N) // 32
    col = 384 + g if s < 4 else 384 + O_rule(N) + g
    return dict(col=col.tolist(), byte=(s if s < 4 else s - 4))
or_groups = [(32, 96, 64), (192, 128, 256), (160,), (224,)]
for gi, Ns in enumerate(or_groups):
    tests = []
    for N in Ns:
        for s in (0, 3, 4, 5):
            t = or_test(N, s); tests.append(t)
            p = or_pred(N, s)
            PRED[t['name']] = dict(rule='O = 4*ceil(G/4), G = ceil(N/32)', O=O_rule(N), G=math.ceil(N / 32),
                                   predicted_cols_by_group=sorted(set(p['col'])), byte=p['byte'],
                                   rival_O_eq_G=sorted(set((384 + (math.ceil(N / 32) if s >= 4 else 0) + np.arange(N) // 32).tolist())),
                                   a_priori=N in (32, 96, 160, 224, 192))
    if gi == 1:   # aligned controls for the AL probes (31-column window at 376)
        for t in (or_test(64, 0, sfb_rel=384, win=(376, 31), tag='ALctl'), or_test(64, 0, sfa_probe=True, sfa_rel=384, sfb_rel=480, win=(376, 31), tag='ALctl')):
            tests.append(t); PRED[t['name']] = dict(col='sfb + n//32' if not t['sfa_probe'] else 'sfa + m//32', byte=0)
    sem_add('o4_ss', tests, 8.0 if gi < 2 else 4.0)
# AL: alignment probes, one per item
for sfb in (381, 382, 385, 386, 388, 392, 400):
    t = or_test(64, 0, sfb_rel=sfb, win=(376, 31), tag='AL')
    PRED[t['name']] = dict(if_runs_and_exact='read column sfb + n//32 byte 0', prior='383 -> 716 MISALIGNED (x_b300/res_k96v_B300.json)')
    sem_add('o4_ss', [t], 3.0)
t = or_test(64, 0, sfa_probe=True, sfa_rel=386, sfb_rel=480, win=(376, 31), tag='AL')
PRED[t['name']] = dict(if_runs_and_exact='read column sfa + m//32 byte 0')
sem_add('o4_ss', [t], 3.0)

# ------------------------------------------------------------------ C5: sm_103a hazards (timing harness cells) ---------------
def tcell(idesc, expect, isint, tag, skip=False):
    row = cfg16(idesc, expect=expect, expect_int=isint, check_col=63, skip_check=skip)
    return dict(tag=tag, idesc='0x%08x' % idesc, expect=expect, isint=isint, skip=skip), row
def t_add(cub, func, cells, fills, timeout, name):
    it = item(cub, func, [w for _, r in cells for w in r], len(cells), list(fills), grid=148, timeout=timeout)
    add(it, ('C5', dict(name=name, func=func, cells=[(m, r) for m, r in cells], fills=['0x%08x' % f for f in fills])))
bf = KINDS['bf16']
t_add(CUB_T, 'mma_h_ss', [tcell(bf[1](128, 64), 16.0, False, 'E0 unedited bf16 M128 N64 control')], (bf[2], bf[2], 0), 6.0, 'E0')
s8 = idesc_dense(128, 64, 2, 1, 1); u8 = idesc_dense(128, 64, 2, 0, 0)
# A = 0xfe bytes (s8 -2 / u8 254), B = 0x01 -> per MMA (K=32): s8 -64, u8 8128; neg control: s8 idesc with the u8 expectation
t_add(CUB_E['imma'], 'mma_h_ss', [tcell(s8, -64, True, 'E1 UTCIMMA s8 (expect -64/MMA)'), tcell(u8, 8128, True, 'E1 UTCIMMA u8 (expect 8128/MMA)'),
                                  tcell(s8, 8128, True, 'E1 negctl s8 idesc, u8 expectation (must fail)')], (0xfefefefe, 0x01010101, 0), 3.0, 'E1')
mx8 = KINDS['mxf8']
t_add(CUB_E['h_b11'], 'mma_h_ss', [tcell(mx8[1](128, 64), 32.0, False, 'E2 bit11 on UTCHMMA (UTCQMMA tmem[URZ]) mxf8 idesc', skip=True)],
      (mx8[2], mx8[2], mx8[3]), 3.0, 'E2')
nv = KINDS['nvf4']
t_add(CUB_E['o4_b11'], 'mma_o4_ss', [tcell(nv[1](128, 64), 64.0, False, 'E3 bit11 on UTCOMMA.BLOCK16 nvf4 idesc', skip=True)],
      (nv[2], nv[2], nv[3]), 3.0, 'E3')
PRED['E0'] = dict(v_per_mma=16.0, bad=0)
PRED['E1'] = dict(decoder='ILLEGAL (edit_imma_disasm_error.json)', outcomes={'715': 'kind::i8 absent on sm_103a silicon',
                  'runs, s8 -64 and u8 8128 per MMA, negctl bad=all': 'UTCIMMA executes as on sm_100a'})
PRED['E2'] = dict(decoder='UTCQMMA ..., tmem[URZ] (core5_edits.json)', analogy='TS scaled UTCQMMA with kind 00 -> 715 (x_b300/res_qsts_asis.json)')
PRED['E3'] = dict(decoder='UTCQMMA ..., tmem[UR26] with b63=1 (core5_edits.json)')

# ------------------------------------------------------------------ write ----------------------------------------------------
sz = [len(json.dumps(it)) for it in ITEMS]
print('items', len(ITEMS), 'by section', {s: sum(1 for m in METAS if m[0] == s) for s in ('C1', 'C3', 'C5')},
      'total MB %.1f, max item MB %.2f' % (sum(sz) / 1e6, max(sz) / 1e6))
pickle.dump(dict(items=ITEMS, metas=METAS), open(os.path.join(HERE, 'items.pkl'), 'wb'))
pickle.dump(FF_EXPECT, open(os.path.join(HERE, 'ff_expect.pkl'), 'wb'))
json.dump(dict(written=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), predictions=PRED), open(os.path.join(HERE, 'predictions.json'), 'w'),
          indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
