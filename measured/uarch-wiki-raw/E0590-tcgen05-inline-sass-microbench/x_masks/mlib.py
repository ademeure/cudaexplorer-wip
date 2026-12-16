"""mlib: images, cfg rows and runner for the msk instrument (edited cubin cub/<artifact>_edit.cubin)."""
import sys, json, base64, zlib, struct, os, pickle, time
import numpy as np
sys.path.insert(0, '<scratch>/mcp')
sys.path.insert(0, '<scratch>/tc5/x_masks')
from kbrun import run_batch, fetch, u32s, seed_u32
from cfglib import idesc_dense, sdesc
from semlib import bf16_code, pack_elems, kmajor_offsets
import gen_msk as G
HERE = os.path.dirname(os.path.abspath(__file__))
ART = 'tc5x_masks_1'
_C = {}
def cubin(art=None):
    art = art or ART
    if art not in _C:
        _C[art] = base64.b64encode(open(os.path.join(HERE, 'cub', art + '_edit.cubin'), 'rb').read()).decode()
    return _C[art]

LO, HI = sdesc(128, 256)          # no-swizzle K-major, LBO 128 B, SBO 256 B
A_OFF = {1: 0, 2: 8192, 3: 16384}  # A variant v at smem offset
B_OFF = {1: 48 * 1024, 2: 60 * 1024, 3: 72 * 1024, 4: 84 * 1024}
TS_COL = {1: 0, 2: 16, 3: 32}      # TS A variant v at TMEM image column (rel col 256 + this)
SENT = 0x4b000000                  # 2^23 (finite: D_old for accumulate tests)
NB = 288                           # B rows (columns of B) written

def bfm(x): return pack_elems(np.vectorize(bf16_code)(x).astype(np.int64), 16)
def place(img, base, mat):          # K-major no swizzle, LBO 128 SBO 256, mat rows x bytes
    R, Kb = mat.shape
    off = kmajor_offsets(R, Kb, 128, 256)
    for r in range(R):
        for kb in range(Kb):
            img[base + int(off[r, kb])] = int(mat[r, kb])
def A_mat(v):
    A = np.zeros((128, 16), np.float32); A[:, 0] = np.arange(1, 129); A[:, 1] = 1; A[:, 2] = v; A[:, 3] = 1; return A
def B_mat(w):
    B = np.zeros((NB, 16), np.float32); B[:, 0] = 1; B[:, 1] = 512.0 * np.arange(1, NB + 1); B[:, 2] = 2.0 ** 18; B[:, 3] = w * 2.0 ** 20
    B[256:, 1] = 512.0 * 256   # columns >= 256 are not bf16-exact with the (n+1) code; keep them = 256 (flagged by decode)
    return B
def decode(u):
    """D value -> (m, n, v, w) for integer-valued D = (m+1) + 512(n+1) + v 2^18 + w 2^20 (None if not that form)."""
    f = np.asarray(u, np.uint32).view(np.float32)
    x = f.astype(np.int64)
    ok = (f == x) & (f > 0) & (f < 2 ** 24)
    return ok, (x & 511) - 1, ((x >> 9) & 511) - 1, (x >> 18) & 3, x >> 20

class Img:
    def __init__(self):
        self.s = bytearray(96 * 1024)
        self.t = np.zeros((128, 256), np.uint32)

def std_img():
    """A1..A3 (v=1..3) in smem and in TMEM (TS layout: lane m, 8 cols of packed bf16 pairs), B1..B4 (w=1..4)."""
    im = Img()
    for v, off in A_OFF.items():
        place(im.s, off, bfm(A_mat(v)))
        codes = np.vectorize(bf16_code)(A_mat(v)).astype(np.uint32)
        im.t[:, TS_COL[v]:TS_COL[v] + 8] = codes[:, 0::2] | (codes[:, 1::2] << 16)
    for w, off in B_OFF.items():
        place(im.s, off, bfm(B_mat(w)))
    return im
_STD = None
def STD():
    global _STD
    if _STD is None: _STD = std_img()
    return _STD

def step(var, M=128, N=64, a=1, b=1, d_rel=0, acc=0, mask=(0,) * 8, ts=False, idesc=None, b_shift_rows=0):
    """var: slot name or pair name. a/b = variant index (smem offset); ts -> A from TMEM variant a."""
    vid = G.VID[var] if var in G.VID else G.PID[var]
    idesc = idesc_dense(M, N) if idesc is None else idesc
    m = list(mask) + [0] * (8 - len(mask))
    return [vid, idesc & 0xffffffff, A_OFF[a], LO, HI, B_OFF[b] + 256 * b_shift_rows, LO, HI, d_rel, 256 + TS_COL[a], acc, 0] + \
           [x & 0xffffffff for x in m] + [0] * 4

def cfg(steps, sent=SENT, img=0, rewrites=()):
    """rewrites: list of (after_step, dst, src, len) (max 2)."""
    h = [img, 0, sent, len(steps), 0xffffffff, 0, 0, 0, 0xffffffff, 0, 0, 0, 0, 0, 0, 0]
    for k, (s, dst, src, ln) in enumerate(rewrites):
        h[4 + 4 * k: 8 + 4 * k] = [s, dst, src, ln]
    row = h[:]
    for s in steps: row += s
    row += [0] * (88 - len(row))
    assert len(row) == 88
    return row

def item(cfgs, imgs=None, timeout=4.0, art=None):
    imgs = imgs or [STD()]
    flat = [w for r in cfgs for w in r]
    simg = b''.join(bytes(im.s) for im in imgs)
    timg = b''.join(im.t.astype('<u4').tobytes() for im in imgs)
    def seedb(b): return {'data_b64': base64.b64encode(zlib.compress(b)).decode(), 'encoding': 'zlib+b64'}
    outs = [{'spec': 'uint32;n=%d' % len(flat), 'seed': seed_u32(flat), 'role': 'input', 'return': {'mode': 'none'}},
            {'spec': 'uint32;n=%d' % (len(cfgs) * 128 * 256), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}},
            {'spec': 'uint32;n=%d' % (6 * len(cfgs)), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'full'}},
            {'spec': 'uint32;n=%d' % (len(simg) // 4), 'seed': seedb(simg), 'role': 'input', 'return': {'mode': 'none'}},
            {'spec': 'uint32;n=%d' % (len(timg) // 4), 'seed': seedb(timg), 'role': 'input', 'return': {'mode': 'none'}}]
    params = [{'ptr': 'output', 'idx': 0}, {'scalar': 'uint32', 'value': len(cfgs)}, {'ptr': 'output', 'idx': 1},
              {'ptr': 'output', 'idx': 2}, {'ptr': 'output', 'idx': 3}, {'ptr': 'output', 'idx': 4}]
    return {'cubins': [cubin(art)], 'func_names': ['msk'], 'n': 1,
            'plan': {'steps': [{'kernel': 0, 'grid': [1, 1, 1], 'block': [128, 1, 1], 'smem': 98304,
                                'params': params, 'clear_outputs': False}]},
            'outputs': outs, 'eval_timeout_s': timeout}

def run(items, tag):
    """run items (<=40 per submit), save raw JSON per submit to raw/<tag>_<k>.json, return list of (status, D[ncfg,128,256] | err, tim)."""
    os.makedirs(os.path.join(HERE, 'raw'), exist_ok=True)
    outs = []
    for k in range(0, len(items), 24):
        raw = run_batch(items[k:k + 24], label=tag)
        json.dump(raw, open(os.path.join(HERE, 'raw', f'{tag}_{k}.json'), 'w'))
        if 'results' not in raw:
            print('NO RESULTS', json.dumps(raw)[:1000]); outs += [('LOST', json.dumps(raw)[:300], None)] * len(items[k:k + 24]); continue
        for res in raw['results']:
            if not res.get('ok') or not res.get('outputs'):
                outs.append(('ERR', str(res.get('error'))[:400], None)); continue
            try:
                D = np.array(u32s(fetch(res['outputs'][1])), dtype=np.uint32).reshape(-1, 128, 256)
                T = u32s(fetch(res['outputs'][2]))
                outs.append(('ok', D, T))
            except Exception as ex:
                outs.append(('ERR', 'fetch ' + str(ex)[:300], None))
    return outs
