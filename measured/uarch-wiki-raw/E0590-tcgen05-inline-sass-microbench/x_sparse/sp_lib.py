"""sp_lib: sparse tcgen05 MMA semantics on the tc5_sem instrument (artifact tc5_sem, patch from tc5_sem.patches.json).

Design: A is the compressed (K/2) operand, one row per m, values = exact powers of two that encode the compressed position j
(within a window of P positions; rows can use different windows). B is one-hot over the logical K: B[n, k] = 1 iff k == n,
so D[m, n] = sum_j A[m, j] * [k_sel(m, j) == n]  -> the bit pattern of D[m, n] lists the j's that selected logical k = n.
Metadata lives in the TMEM image (image col c = TMEM col 256 + c), pointed to by meta_rel.
"""
import sys, os, json, pickle, time
sys.path.insert(0, '<scratch>/tc5/x_sparse')
from semrun import *
import numpy as np
SENT = 0x7fc0dead
HERE = '<scratch>/tc5/x_sparse'

def km_none(lbo, sbo):
    return lambda base, r, kb: base + (r // 8) * sbo + (kb // 16) * lbo + (r % 8) * 16 + kb % 16

def place_km(img, base, mat):
    """K-major, no swizzle, core matrices (8 rows x 16 B) contiguous along K: LBO=128, SBO=Kb*8."""
    R, Kb = mat.shape
    sbo = (Kb // 16) * 128
    fn = km_none(128, sbo)
    for r in range(R):
        for kb in range(Kb):
            img[fn(base, r, kb)] = int(mat[r, kb])
    return sdesc(128, sbo)

def e2m1_code(v):
    t = {0: 0, 0.5: 1, 1: 2, 1.5: 3, 2: 4, 3: 5, 4: 6, 6: 7}
    s = 8 if v < 0 else 0
    return s | t[abs(v)]

# kind -> form, idesc(M, N, **kw), element bits, logical sparse K, codec, int?, pow range (lo exponent, P), scale (fmt, one code)
KIND = {
 'bf16': dict(form='h_ss', idf=lambda M, N, **k: idesc_dense(M, N, 1, 1, 1, **k), bits=16, K=32, enc=bf16_code, isint=False, p0=0, P=16),
 'f16':  dict(form='h_ss', idf=lambda M, N, **k: idesc_dense(M, N, 1, 0, 0, **k), bits=16, K=32, enc=f16_code, isint=False, p0=0, P=15),
 'tf32': dict(form='h_ss', idf=lambda M, N, **k: idesc_dense(M, N, 1, 2, 2, **k), bits=32, K=16, enc=tf32_code, isint=False, p0=0, P=8),
 'e4m3': dict(form='q_ss', idf=lambda M, N, **k: idesc_dense(M, N, 1, 0, 0, **k), bits=8, K=64, enc=e4m3_code, isint=False, p0=0, P=8),
 'u8':   dict(form='i_ss', idf=lambda M, N, **k: idesc_dense(M, N, 2, 0, 0, **k), bits=8, K=64, enc=lambda v: int(v), isint=True, p0=0, P=8),
 'mxf8': dict(form='qs_ss', idf=lambda M, N, **k: idesc_bs(M, N, 0, 0, 1, **k), bits=8, K=64, enc=e4m3_code, isint=False, p0=0, P=8, sf=0x7f),
 'mxf4': dict(form='o2_ss', idf=lambda M, N, **k: idesc_bs(M, N, 1, 1, 1, **k), bits=4, K=128, enc=e2m1_code, isint=False, p0=-1, P=4, sf=0x7f),
 'nvf4': dict(form='o4_ss', idf=lambda M, N, **k: idesc_bs(M, N, 1, 1, 0, **k), bits=4, K=128, enc=e2m1_code, isint=False, p0=-1, P=4, sf=0x38),
}

def pack(codes, bits):
    return pack_elems(np.asarray(codes, dtype=np.int64), bits)

def a_matrix(kind, M, windows):
    """compressed A (M x K/2) codes: row m uses window windows[m]: A[m, j] = 2^(p0 + j - w*P) for j in window, else 0."""
    k = KIND[kind]; Kc = k['K'] // 2; P = k['P']
    vals = np.zeros((M, Kc))
    for m in range(M):
        w = windows[m]
        for j in range(w * P, min((w + 1) * P, Kc)):
            vals[m, j] = 2.0 ** (k['p0'] + j - w * P)
    codes = np.vectorize(k['enc'])(vals).astype(np.int64)
    return vals, codes

def b_onehot(kind, N, shift=0):
    """B (N x K) with B[n, k] = 1 iff k == n + shift."""
    k = KIND[kind]; K = k['K']
    vals = np.zeros((N, K))
    for n in range(N):
        if 0 <= n + shift < K: vals[n, n + shift] = 1.0
    return vals, np.vectorize(k['enc'])(vals).astype(np.int64)

def nwin(kind):
    k = KIND[kind]; return -(-(k['K'] // 2) // k['P'])

def build(kind, M=128, N=None, meta_img=None, windows=None, sp=1, sp_id2=0, meta_rel=256, form=None, ts=False, extra_idesc=0,
          nmma=1, d_rel=0, a_rows=128, bshift=0, b_override=None, a_override=None):
    """returns (cfg, Img, info). meta_img: np.uint32 [128, ncol] written at image cols starting at meta_rel-256 (if meta_rel in 256..511)."""
    k = KIND[kind]; K = k['K']; N = N or K
    windows = windows if windows is not None else [m % nwin(kind) for m in range(a_rows)]
    av, ac = a_matrix(kind, a_rows, windows) if a_override is None else a_override
    bv, bc = b_onehot(kind, max(N, 8), bshift) if b_override is None else b_override
    img = Img()
    adesc = place_km(img.s, 0, pack(ac, k['bits']))
    bdesc = place_km(img.s, 48 * 1024, pack(bc, k['bits']))
    if 'sf' in k:
        img.t[:, 128:256] = k['sf'] * 0x01010101
    if meta_img is not None:
        c0 = int(os.environ.get('META_IMG_COL', (meta_rel & 0xffff) - 256))
        img.t[:, c0:c0 + meta_img.shape[1]] = meta_img
    idesc = k['idf'](M, N, sparse=sp, sp_id2=sp_id2) | extra_idesc
    f = form or k['form']
    cfg = sem_cfg(idesc, a_desc=adesc, b_desc=bdesc, meta_rel=meta_rel, sfa_rel=384, sfb_rel=448, nmma=nmma, d_rel=d_rel)
    return cfg, img, dict(kind=kind, M=M, N=N, windows=list(windows), form=f, avals=av)

def d_lane_rows(M, ws=False):
    """row m -> TMEM lane of D (dense layouts): M=128 lane m; M=64 (non-ws) lane (m//16)*32 + m%16."""
    if M == 128 or ws: return list(range(M))
    if M == 64: return [(m // 16) * 32 + m % 16 for m in range(64)]
    raise ValueError(M)

def decode(kind, D, info, lanes=None):
    """D: uint32 [128, 256] -> sel[m] = dict j -> list of n (logical k) that j contributed to; plus 'junk' entries."""
    k = KIND[kind]; M = info['M']; N = info['N']; P = k['P']; p0 = k['p0']
    lanes = lanes or d_lane_rows(M)
    F = D.view(np.int32).astype(np.float64) if k['isint'] else D.view(np.float32).astype(np.float64)
    out = []
    for m in range(M):
        row = F[lanes[m], :N]
        w = info['windows'][m]
        sel = {}
        junk = []
        for n in range(N):
            v = row[n]
            if D[lanes[m], n] == SENT: junk.append((n, 'SENT')); continue
            if v == 0: continue
            x = v / 2.0 ** p0
            # decompose into powers 2^b, b in [0, P)
            iv = int(round(x)) if abs(x - round(x)) < 1e-9 else None
            if iv is None or iv < 0 or iv >= (1 << P):
                junk.append((n, float(v))); continue
            for b in range(P):
                if iv >> b & 1:
                    sel.setdefault(w * P + b, []).append(n)
        out.append(dict(sel=sel, junk=junk))
    return out

def merge_windows(decs_by_run):
    """decs from several runs whose windows differ per row -> combined sel per m."""
    M = len(decs_by_run[0]); comb = []
    for m in range(M):
        s = {}; junk = []
        for d in decs_by_run:
            for j, ns in d[m]['sel'].items(): s.setdefault(j, []).extend(ns)
            junk += d[m]['junk']
        comb.append(dict(sel=s, junk=junk))
    return comb

def run_tests(tests, label, per_item=8, timeout=3.0, cache=None):
    """tests: list of dict(cfg, img, form, ...). Groups tests with the same form into items of per_item cfgs.
    Returns list of (status, D[128,256] or err) aligned with tests. Caches raw dumps to cache (npz-like pickle)."""
    if cache and os.path.exists(cache):
        return pickle.load(open(cache, 'rb'))
    if os.environ.get('SP_COLLECT') and cache:
        # collect mode: stash (cache, tests, per_item, timeout) for a combined runner (run_combined.py) and stop
        f = os.environ['SP_COLLECT']
        L = pickle.load(open(f, 'rb')) if os.path.exists(f) else []
        L.append(dict(cache=cache, tests=[dict(cfg=t['cfg'], img=t['img'], form=t['form']) for t in tests], per_item=per_item, timeout=timeout))
        pickle.dump(L, open(f, 'wb'))
        print('COLLECTED', cache, len(tests)); raise SystemExit(0)
    order = []
    groups = {}
    for i, t in enumerate(tests):
        groups.setdefault(t['form'], []).append(i)
    items, idx = [], []
    for form, ids in groups.items():
        for b in range(0, len(ids), per_item):
            g = ids[b:b + per_item]
            cfgs = []
            for q, i in enumerate(g):
                c = list(tests[i]['cfg']); c[15] = q; cfgs.append(c)
            items.append(sem_item(form, cfgs, [tests[i]['img'] for i in g], timeout=timeout)); idx.append(g)
    res = [None] * len(tests)
    raws = []
    for b0 in range(0, len(items), 40):
        r = run_batch(items[b0:b0 + 40], label=label)
        raws.append({k: v for k, v in r.items() if k != 'results'})
        rl = r.get('results', [])
        for g, rr in zip(idx[b0:b0 + 40], rl + [None] * (len(idx[b0:b0 + 40]) - len(rl))):
            if rr is None or not rr.get('ok') or not rr.get('outputs'):
                err = 'NO RESULT' if rr is None else (str(rr.get('error')) + ' ' + str(rr.get('error_envelope', ''))[:300])[:600]
                for i in g: res[i] = ('ERR', err, None)
                continue
            D = np.array(u32s(fetch(rr['outputs'][1])), dtype=np.uint32).reshape(-1, 128, 256)
            T = u32s(fetch(rr['outputs'][2]))
            for q, i in enumerate(g): res[i] = ('ok', D[q], T[3 * q:3 * q + 3])
    if cache:
        pickle.dump(res, open(cache, 'wb'))
    return res
