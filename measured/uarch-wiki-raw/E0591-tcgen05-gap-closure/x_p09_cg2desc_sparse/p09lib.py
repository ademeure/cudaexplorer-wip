"""p09lib: helpers for package p09_cg2desc_sparse (E0590). Item builders for the existing instruments
(cg2s_* = tc5x_scaled_3 2-CTA dense dump, sem2c_* = tc5x_sparse_2 / tc5x_p09_cg2desc_sparse_1 2-CTA sparse dump,
sem_* = tc5_sem / tc5x_blockscale_1 / tc5x_p09_cg2desc_sparse_2 1-CTA dump), tag codecs, layout models, sparse references."""
import sys, os, json, base64, zlib, hashlib, struct, pickle
import numpy as np
SP = '<scratch>'
HERE = SP + '/tc5/x_p09_cg2desc_sparse'
sys.path.insert(0, SP + '/mcp'); sys.path.insert(0, HERE)
from kbrun import seed_u32
from cfglib import idesc_dense, idesc_bs, sdesc
from semlib import bf16_code, f16_code, tf32_code, e4m3_code, e5m2_code, e2m3_code, e3m2_code, e2m1_code, pack_elems
SENT = 0x7fc0dead

# ---------------- cubins (sha-checked against the patch files) ----------------
def _b64(path, pj, raw=False):
    d = open(path, 'rb').read()
    b = d if raw else base64.b64decode(d.strip())
    assert hashlib.sha256(b).hexdigest() == json.load(open(pj))['all']['sha'], path
    return base64.b64encode(b).decode()
T5 = SP + '/tc5'
CUB = {
    'cg2s': lambda: _b64(T5 + '/x_scaled/cub/tc5x_scaled_3.cubin', T5 + '/x_scaled/tc5x_scaled_3.patches.json', raw=True),
    'sem2c_old': lambda: _b64(T5 + '/x_sparse/tc5x_sparse_2.cubin.b64', T5 + '/x_sparse/tc5x_sparse_2.patches.json'),
    'sem2c_new': lambda: _b64(HERE + '/tc5x_p09_cg2desc_sparse_1.cubin.b64', HERE + '/tc5x_p09_cg2desc_sparse_1.patches.json'),
    'wsts': lambda: _b64(HERE + '/tc5x_p09_cg2desc_sparse_2.cubin.b64', HERE + '/tc5x_p09_cg2desc_sparse_2.patches.json'),
    'sem': lambda: _b64(T5 + '/x_sparse/tc5_sem.cubin.b64', T5 + '/gen/tc5_sem.patches.json'),
    'bs1': lambda: _b64(T5 + '/x_desc2/tc5x_blockscale_1.cubin.b64', T5 + '/x_blockscale/tc5x_blockscale_1.patches.json'),
}
_CC = {}
def cub(k):
    if k not in _CC: _CC[k] = CUB[k]()
    return _CC[k]
FUNC_CUB = {'cg2s_h_ss': 'cg2s', 'cg2s_h_ts': 'cg2s', 'sem2c_h_ss': 'sem2c_old', 'sem2c_q_ss': 'sem2c_old',
            'sem2c_i_ss': 'sem2c_new', 'sem2c_qs_ss': 'sem2c_new', 'sem2c_o2_ss': 'sem2c_new',
            'sem_qws_ts': 'wsts', 'sem_iws_ts': 'wsts', 'sem_o2_ts': 'bs1'}
def func_cub(f): return FUNC_CUB.get(f, 'sem')

class Img:
    def __init__(self):
        self.s = bytearray(96 * 1024)
        self.t = np.zeros((128, 256), dtype=np.uint32)   # TMEM columns 256..511

def _seedb(b): return {'data_b64': base64.b64encode(zlib.compress(b)).decode(), 'encoding': 'zlib+b64'}

def item(func, cfgs, imgs, timeout=3.0):
    """one KernelBox item. cg2s_*: cfg[15] = base image index (rank adds 1); sem2c_*: cfg[15] = pair index q (images 2q+rank);
    sem_*: cfg[15] = image index. imgs: flat list of Img."""
    flat = [w & 0xffffffff for r in cfgs for w in r]
    simg = b''.join(bytes(im.s) for im in imgs)
    timg = b''.join(im.t.astype('<u4').tobytes() for im in imgs)
    two = func.startswith('cg2s') or func.startswith('sem2c')
    nper = 2 if two else 1
    outs = [{'spec': 'uint32;n=%d' % len(flat), 'seed': seed_u32(flat), 'role': 'input', 'return': {'mode': 'none'}},
            {'spec': 'uint32;n=%d' % (len(cfgs) * nper * 128 * 256), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}},
            {'spec': 'uint32;n=%d' % (3 * nper * len(cfgs)), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'full'}},
            {'spec': 'uint32;n=%d' % (len(simg) // 4), 'seed': _seedb(simg), 'role': 'input', 'return': {'mode': 'none'}},
            {'spec': 'uint32;n=%d' % (len(timg) // 4), 'seed': _seedb(timg), 'role': 'input', 'return': {'mode': 'none'}}]
    params = [{'ptr': 'output', 'idx': 0}, {'scalar': 'uint32', 'value': len(cfgs)}, {'ptr': 'output', 'idx': 1},
              {'ptr': 'output', 'idx': 2}, {'ptr': 'output', 'idx': 3}, {'ptr': 'output', 'idx': 4}]
    if func.startswith('cg2s'):
        db = bytes(len(imgs) * 128 * 256 * 4)
        outs.append({'spec': 'uint32;n=%d' % (len(db) // 4), 'seed': _seedb(db), 'role': 'input', 'return': {'mode': 'none'}})
        params.append({'ptr': 'output', 'idx': 5})
    return {'cubins': [cub(func_cub(func))], 'func_names': [func], 'n': 1,
            'plan': {'steps': [{'kernel': 0, 'grid': [2 if two else 1, 1, 1], 'block': [128, 1, 1], 'smem': 98304,
                                'params': params, 'clear_outputs': False}]},
            'outputs': outs, 'eval_timeout_s': timeout}

def cfg_sem(idesc, a_off=0, a_desc=(0, 0), b_off=48 * 1024, b_desc=(0, 0), d_rel=0, a_tmem_rel=256, sfa_rel=384, sfb_rel=448,
            meta_rel=0xffffffff, w12=1, ncols=256, sentinel=SENT, img=0):
    """sem_* / sem2c_* cfg (w12 = nmma | mask<<8 for sem2c)."""
    return [idesc & 0xffffffff, a_off, a_desc[0], a_desc[1], b_off, b_desc[0], b_desc[1], d_rel, a_tmem_rel,
            sfa_rel, sfb_rel, meta_rel & 0xffffffff, w12, ncols, sentinel, img]

def cfg_cg2s(idesc, a_off=0, a_desc=(0, 0), b_off=48 * 1024, b_desc=(0, 0), d_rel=0, a_tmem_rel=256, mode=3, c0=0, ncols=64,
             sentinel=SENT, img=0):
    return [idesc & 0xffffffff, a_off, a_desc[0], a_desc[1], b_off, b_desc[0], b_desc[1], d_rel, a_tmem_rel, 384, 448, 3, mode,
            (c0 << 16) | ncols, sentinel, img]

# ---------------- bf16 tags ----------------
_T = np.array([c for c in range(65536) if 1 <= ((c >> 7) & 0xff) <= 254 and (c & 0x7fff) != 0x3f80], dtype=np.uint32)
INV = np.full(65536, -1, dtype=np.int64); INV[_T] = np.arange(len(_T))
def dec_tag(dw):
    """D f32 words -> tag index (-1 not a tag, -4 sentinel)."""
    dw = np.asarray(dw, dtype=np.uint32)
    idx = np.where((dw & 0xffff) == 0, INV[dw >> 16], -1)
    return np.where(dw == SENT, -4, idx)

# ---------------- address models (x_desc2/dlib.py laws) ----------------
SWZ_S = {0: 0, 2: 128, 4: 64, 6: 32}
def swz_phys(a, S, bo=0):
    a = np.asarray(a, dtype=np.int64)
    if S == 0: return a
    ph = ((a >> 7) - bo) & (S // 16 - 1)
    return a ^ (ph << 4)
def kmaj(start, R, K, eb, lbo, sbo, swz=0, bo=0):
    r = np.arange(R)[:, None]; kb = (np.arange(K) * eb)[None, :]
    S = SWZ_S[swz]
    if S == 0:
        return start + (r // 8) * sbo + (kb // 16) * lbo + (r % 8) * 16 + kb % 16
    a = start + (r // 8) * sbo + (r % 8) * S + kb % S + (kb // S) * lbo
    return swz_phys(a, S, bo)
def mnmaj(start, R, K, eb, lbo, sbo, swz=0, bo=0):
    mb = (np.arange(R) * eb)[:, None]; k = np.arange(K)[None, :]
    S = SWZ_S[swz]
    if S == 0:
        return start + (mb // 16) * sbo + (k // 8) * lbo + (k % 8) * 16 + mb % 16
    a = start + (mb // S) * lbo + (k // 8) * sbo + (k % 8) * S + mb % S
    return swz_phys(a, S, bo)

def place_km(buf, base, mat_bytes):
    """K-major no swizzle, LBO=128, SBO=Kb*8 (sp_lib.place_km)."""
    R, Kb = mat_bytes.shape
    sbo = (Kb // 16) * 128
    for r in range(R):
        for kb in range(Kb):
            buf[base + (r // 8) * sbo + (kb // 16) * 128 + (r % 8) * 16 + kb % 16] = int(mat_bytes[r, kb])
    return sdesc(128, sbo)

def pack(codes, bits): return pack_elems(np.asarray(codes, dtype=np.int64), bits)

# ---------------- sparse kinds ----------------
def _s8(v): return int(v) & 0xff
KIND = {
 'bf16': dict(form='h_ss', idf=lambda M, N, **k: idesc_dense(M, N, 1, 1, 1, **k), bits=16, K=32, enc=bf16_code, isint=False, G=4, w16=True),
 'f16':  dict(form='h_ss', idf=lambda M, N, **k: idesc_dense(M, N, 1, 0, 0, **k), bits=16, K=32, enc=f16_code, isint=False, G=4, w16=True),
 'tf32': dict(form='h_ss', idf=lambda M, N, **k: idesc_dense(M, N, 1, 2, 2, **k), bits=32, K=16, enc=tf32_code, isint=False, G=2, w16=True),
 'e4m3': dict(form='q_ss', idf=lambda M, N, **k: idesc_dense(M, N, 1, 0, 0, **k), bits=8, K=64, enc=e4m3_code, isint=False, G=4),
 'e5m2': dict(form='q_ss', idf=lambda M, N, **k: idesc_dense(M, N, 1, 1, 1, **k), bits=8, K=64, enc=e5m2_code, isint=False, G=4),
 'e3m2': dict(form='q_ss', idf=lambda M, N, **k: idesc_dense(M, N, 1, 4, 4, **k), bits=8, K=64, enc=e3m2_code, isint=False, G=4),
 'e2m1': dict(form='q_ss', idf=lambda M, N, **k: idesc_dense(M, N, 1, 5, 5, **k), bits=8, K=64, enc=e2m1_code, isint=False, G=4),
 'u8':   dict(form='i_ss', idf=lambda M, N, **k: idesc_dense(M, N, 2, 0, 0, **k), bits=8, K=64, enc=_s8, isint=True, G=4),
 's8':   dict(form='i_ss', idf=lambda M, N, **k: idesc_dense(M, N, 2, 1, 1, **k), bits=8, K=64, enc=_s8, isint=True, G=4),
 'mxf8': dict(form='qs_ss', idf=lambda M, N, **k: idesc_bs(M, N, 0, 0, 1, **k), bits=8, K=64, enc=e4m3_code, isint=False, G=4, sf=0x7f),
 'mxf4': dict(form='o2_ss', idf=lambda M, N, **k: idesc_bs(M, N, 1, 1, 1, **k), bits=4, K=128, enc=e2m1_code, isint=False, G=8, sf=0x7f),
}
VALS = {'bf16': [-3, -2, -1, 0, 1, 2, 3], 'f16': [-3, -2, -1, 0, 1, 2, 3], 'tf32': [-3, -2, -1, 0, 1, 2, 3],
        'e4m3': [-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3], 'e5m2': [-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3], 'e3m2': [-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3],
        'e2m1': [-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3], 'u8': list(range(16)), 's8': list(range(-8, 8)),
        'mxf8': [-3, -2, -1, 0, 1, 2, 3], 'mxf4': [-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3]}

def meta_loc(kind, Mloc, ml, g, sel):
    """(column offset, lane, nibble) of metadata (local row ml, group g) for a 1-CTA shape Mloc in {128, 64} (README 2.8)."""
    dl = ml if Mloc == 128 else (ml // 16) * 32 + ml % 16
    if KIND[kind].get('w16'):
        return sel, (dl & ~15) | (ml & 7) | ((g // 4) << 3), 4 * ((ml >> 3) & 1) + g % 4
    return sel + g // 8, dl, g % 8

def sparse_case(rng, kind, M, N, cg2, sel=0, meta_col=256, meta_lane=0):
    """random sparse case. Returns imgs (list: 1 or 2 Img), cfg pieces, ref [M,N], dmap (m -> (rank, lane)).
    cg2: M=256 -> rank m//128 uses the M=128 law on m%128; M=128 -> rank m//64, M=64 law on m%64 (README 2.8)."""
    k = KIND[kind]; K = k['K']; Kc = K // 2; G = k['G']; NG = K // G; per = Kc // NG
    av = rng.choice(VALS[kind], size=(M, Kc)).astype(np.float64)
    bv = rng.choice(VALS[kind], size=(N, K)).astype(np.float64)
    ac = np.vectorize(k['enc'])(av).astype(np.int64); bc = np.vectorize(k['enc'])(bv).astype(np.int64)
    nr = 2 if cg2 else 1
    metas = [rng.integers(0, 2 ** 32, size=(128, 256), dtype=np.uint64).astype(np.uint32) for _ in range(nr)]
    valid = [0x4, 0xe] if kind == 'tf32' else [0x4, 0x8, 0xc, 0x9, 0xd, 0xe]
    codes = rng.choice(valid, size=(M, NG))
    rows = M // 2 if cg2 else M
    Mloc = 128 if rows == 128 else 64
    c0 = meta_col - 256
    dmap = []
    for m in range(M):
        r, ml = (m // rows, m % rows)
        dl = ml if Mloc == 128 else (ml // 16) * 32 + ml % 16
        dmap.append((r, dl))
        for g in range(NG):
            c, lane, nib = meta_loc(kind, Mloc, ml, g, sel)
            w = int(metas[r][lane, c0 + c]); metas[r][lane, c0 + c] = (w & ~(0xf << 4 * nib)) | (int(codes[m, g]) << 4 * nib)
    ref = np.zeros((M, N))
    for m in range(M):
        for g in range(NG):
            cd = int(codes[m, g]); i0 = min(cd & 3, 2); i1 = max(cd >> 2, 1)
            for s in range(per):
                j = g * per + s
                if kind == 'tf32': kk = 2 * g + (1 if cd == 0xe else 0)
                elif kind in ('mxf4', 'nvf4'): kk = 8 * g + 2 * (i0 if s < 2 else i1) + (s % 2)
                else: kk = 4 * g + (i0 if s == 0 else i1)
                ref[m, :] += av[m, j] * bv[:N, kk]
    imgs = []
    for r in range(nr):
        img = Img()
        A = ac[r * rows:(r + 1) * rows] if cg2 else ac
        B = bc[r * (N // 2):(r + 1) * (N // 2)] if cg2 else bc
        ad = place_km(img.s, 0, pack_kind(kind, A)); bd = place_km(img.s, 48 * 1024, pack_kind(kind, B))
        img.t[:, :] = metas[r]
        if 'sf' in k: img.t[:, 128:256] = k['sf'] * 0x01010101
        imgs.append(img)
    idesc = k['idf'](M, N, sparse=1, sp_id2=sel)
    return dict(imgs=imgs, idesc=idesc, ad=ad, bd=bd, ref=ref, dmap=dmap, kind=kind, M=M, N=N, meta_rel=meta_col | (meta_lane << 16),
                av=av, bv=bv, ac=ac, codes=codes)

def dense_case(rng, kind, M, N, cg2=False):
    """random dense case (K = K_sparse/2 per MMA). smem K-major no swizzle; cg2 splits A rows / B rows across ranks."""
    k = KIND[kind]; K = k['K'] // 2
    av = rng.choice(VALS[kind], size=(M, K)).astype(np.float64); bv = rng.choice(VALS[kind], size=(N, K)).astype(np.float64)
    ac = np.vectorize(k['enc'])(av).astype(np.int64); bc = np.vectorize(k['enc'])(bv).astype(np.int64)
    nr = 2 if cg2 else 1; rows = M // nr
    imgs = []
    for r in range(nr):
        img = Img()
        ad = place_km(img.s, 0, pack(ac[r * rows:(r + 1) * rows], k['bits'])); bd = place_km(img.s, 48 * 1024, pack(bc[r * (N // nr):(r + 1) * (N // nr)], k['bits']))
        if 'sf' in k: img.t[:, 128:256] = k['sf'] * 0x01010101
        imgs.append(img)
    return dict(imgs=imgs, idesc=k['idf'](M, N), ad=ad, bd=bd, ref=av @ bv.T, kind=kind, M=M, N=N, av=av, bv=bv, ac=ac, bc=bc)

def Dval(D, isint):
    return D.view(np.int32).astype(np.float64) if isint else D.view(np.float32).astype(np.float64)

def ref_from(case, loc, imgs=None):
    """reference D from the metadata actually stored in the images, read at loc(m, g) -> (rank, lane, image col, nibble)."""
    kind = case['kind']; k = KIND[kind]; K = k['K']; Kc = K // 2; G = k['G']; NG = K // G; per = Kc // NG
    av, bv, M, N = case['av'], case['bv'], case['M'], case['N']
    imgs = imgs or case['imgs']
    ref = np.zeros((M, N))
    for m in range(M):
        for g in range(NG):
            r, lane, c, nib = loc(m, g)
            if c < 0 or c >= 256: return None
            cd = (int(imgs[r].t[lane, c]) >> (4 * nib)) & 0xf
            i0 = min(cd & 3, 2); i1 = max(cd >> 2, 1)
            for s in range(per):
                j = g * per + s
                if kind == 'tf32':
                    # README 2.8: value = tf32trunc((H[idx1]<<16)|H[idx0]); exact only for codes 0x0/0x4/0xE/0xF -> mark others NaN
                    if cd in (0x0, 0x4): kk = 2 * g
                    elif cd in (0xe, 0xf): kk = 2 * g + 1
                    else: ref[m, :] = np.nan; continue
                elif kind in ('mxf4', 'nvf4'): kk = 8 * g + 2 * (i0 if s < 2 else i1) + (s % 2)
                else: kk = 4 * g + (i0 if s == 0 else i1)
                ref[m, :] += av[m, j] * bv[:N, kk]
    return ref

def law_loc(case, sel=0, cg2=True, mloc_override=None, col_shift=0):
    """loc function of the README 2.8 law for this case (meta col from case['meta_rel'])."""
    kind, M = case['kind'], case['M']
    rows = M // 2 if cg2 else M
    Mloc = mloc_override or (128 if rows == 128 else 64)
    c0 = (case['meta_rel'] & 0xffff) - 256 + col_shift
    def f(m, g):
        r, ml = (m // rows, m % rows)
        c, lane, nib = meta_loc(kind, Mloc, ml, g, sel)
        return r, lane, c0 + c, nib
    return f

# ---- sub-byte f8f6f4 in smem: chunk16 (16 elements bit-packed LSB-first into the first 2w bytes of each 16-B chunk) ----
CHUNK_W = {'e3m2': 6, 'e2m1': 4}
def pack_kind(kind, codes):
    k = KIND[kind]
    if kind in CHUNK_W:
        w = CHUNK_W[kind]; R, K = codes.shape; out = np.zeros((R, K), dtype=np.int64)   # K elements -> K bytes (K/16 chunks)
        for r in range(R):
            for c0 in range(0, K, 16):
                v = 0
                for e in range(16): v |= (int(codes[r, c0 + e]) & ((1 << w) - 1)) << (w * e)
                for b in range(16): out[r, c0 + b] = (v >> (8 * b)) & 0xff if b < 2 * w else 0
        return out
    return pack(codes, k['bits'])
