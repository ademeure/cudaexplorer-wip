"""cwlib (E0590 p11_collA): image, cfg rows, items, decode for kernel cw (gen_cw.py, artifact tc5x_p11_collA_1)."""
import sys, json, base64, zlib, os
import numpy as np
SP = '<scratch>'
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SP + '/mcp'); sys.path.insert(0, HERE)
from kbrun import run_batch, fetch, u32s, seed_u32, get_patched_cubin
from cfglib import idesc_dense, sdesc
from semlib import bf16_code, pack_elems, kmajor_offsets

ART = 'tc5x_p11_collA_1'
LO, HI = sdesc(128, 256)
SENT = 0x4b000000                       # 2^23
def AO(u): return 4096 * (u - 1)        # A slot u (1..8): A(v=1,u)
def BO(w): return 32768 + 2048 * (w - 1)  # B N64 slot w (1..12)
BO256 = 57344                           # B N256 slot, w = 1
SCRATCH = 65536                         # 64K..96K unused (dummy rewrite target)
CW = 144

def bfm(x): return pack_elems(np.vectorize(bf16_code)(x).astype(np.int64), 16)
def place(img, base, mat):
    R, Kb = mat.shape
    off = kmajor_offsets(R, Kb, 128, 256)
    for r in range(R):
        for kb in range(Kb):
            img[base + int(off[r, kb])] = int(mat[r, kb])
def A_mat(v, u):
    A = np.zeros((128, 16), np.float32); A[:, 0] = np.arange(1, 129); A[:, 1] = 1; A[:, 2] = v; A[:, 3] = u; return A
def B_mat(w, nb):
    B = np.zeros((nb, 16), np.float32); B[:, 0] = 1; B[:, 1] = 512.0 * np.arange(1, nb + 1); B[:, 2] = 2.0 ** 18; B[:, 3] = w * 2.0 ** 20
    return B
def model_D(A, B):
    """exact fp32 D = A B^T for these integer-valued operands (all partial sums exact < 2^24)."""
    return (A.astype(np.float64) @ B.astype(np.float64).T).astype(np.float32)

def std_img():
    s = bytearray(96 * 1024)
    for u in range(1, 9): place(s, AO(u), bfm(A_mat(1, u)))
    for w in range(1, 13): place(s, BO(w), bfm(B_mat(w, 64)))
    place(s, BO256, bfm(B_mat(1, 256)))
    return s
V2CODE = bf16_code(2.0)

def decode(x):
    f = np.asarray(x, np.uint32).view(np.float32)
    xi = f.astype(np.int64)
    ok = (f == xi) & (f > 0) & (f < 2 ** 24)
    return ok, (xi & 511) - 1, ((xi >> 9) & 511) - 1, (xi >> 18) & 3, xi >> 20

def step(var, N=64, nw=1, astride=0, bstride=0, dstride=0, a1=1, b1=None, d1=0, a2=1, d2=64, a3=4, d3=128, g=0, f=0, dly=0, q=0,
         nk=0, ra=None, rv=V2CODE, bsel=0, bwarp=0, b256=None):
    """a*/b1 are slot ids (A slot u, B N64 slot w); N=256 uses the N256 B slot."""
    if b256 is None: b256 = (N == 256)
    boff = BO256 if b256 else BO(b1 or 1)
    raoff = AO(a1) if ra is None else ra
    P = [1 << (var - 1), nw, idesc_dense(128, N), astride, bstride, dstride, AO(a1), boff, d1, AO(a2), d2, AO(a3), d3, g, f, dly, q, nk,
         raoff, rv, bsel, bwarp, LO, HI, 0] + [0] * 7
    assert len(P) == 32
    return P

def cfg(steps, out_off, mode=1, rewrites=(), img=0):
    h = [img, out_off, SENT, len(steps), 0xffffffff, 0, 0, 0, 0xffffffff, 0, 0, 0, mode, 0, 0, 0]
    for k, (s, dst, src, ln) in enumerate(rewrites):
        h[4 + 4 * k: 8 + 4 * k] = [s, dst, src, ln]
    row = h[:]
    for s in steps: row += s
    row += [0] * (CW - len(row))
    assert len(row) == CW
    return row

def out_words(mode): return 128 * 512 if mode == 0 else 16 * 128

_CUB = {}
def cubin():
    if 'c' not in _CUB:
        P = json.load(open(os.path.join(HERE, ART + '.patches.json')))['all']
        cb, sha = get_patched_cubin(ART, 'cw', P['patch_id'], P['sha'])
        _CUB['c'] = cb
    return _CUB['c']

def item(rows, total_out, img_bytes, timeout=6.0):
    flat = [w for r in rows for w in r]
    def seedb(b): return {'data_b64': base64.b64encode(zlib.compress(b)).decode(), 'encoding': 'zlib+b64'}
    outs = [{'spec': 'uint32;n=%d' % len(flat), 'seed': seed_u32(flat), 'role': 'input', 'return': {'mode': 'none'}},
            {'spec': 'uint32;n=%d' % total_out, 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}},
            {'spec': 'uint32;n=%d' % (64 * len(rows)), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'full'}},
            {'spec': 'uint32;n=%d' % (len(img_bytes) // 4), 'seed': seedb(bytes(img_bytes)), 'role': 'input', 'return': {'mode': 'none'}}]
    params = [{'ptr': 'output', 'idx': 0}, {'scalar': 'uint32', 'value': len(rows)}, {'ptr': 'output', 'idx': 1},
              {'ptr': 'output', 'idx': 2}, {'ptr': 'output', 'idx': 3}]
    return {'cubins': [cubin()], 'func_names': ['cw'], 'n': 1,
            'plan': {'steps': [{'kernel': 0, 'grid': [1, 1, 1], 'block': [128, 1, 1], 'smem': 98304,
                                'params': params, 'clear_outputs': False}]},
            'outputs': outs, 'eval_timeout_s': timeout}

class Group:
    """collects cells (name, steps, mode, rewrites, meta) into one item; tracks out offsets."""
    def __init__(self, name):
        self.name, self.cells, self.off = name, [], 0
    def add(self, cname, steps, mode=1, rewrites=(), **meta):
        self.cells.append(dict(name=cname, row=cfg(steps, self.off, mode, rewrites), mode=mode, off=self.off, meta=meta,
                               steps=steps, rewrites=list(rewrites)))
        self.off += out_words(mode)
    def build(self, img, timeout=6.0):
        return item([c['row'] for c in self.cells], self.off, img, timeout)

def region(D, mode, lane_cols, d, N):
    """tags in D region [d, d+N): returns dict(status, tags=set((v, uw)), mapping_ok, nsent, nbad)."""
    if mode == 0:
        cols = list(range(d, d + N)); vals = D.reshape(128, 512)[:, d:d + N]
    else:
        cols = [c for c in lane_cols if d <= c < d + N]
        idx = [lane_cols.index(c) for c in cols]
        vals = D.reshape(16, 128)[idx, :].T          # [lane, k]
    vals = np.asarray(vals, np.uint32)
    nsent = int((vals == SENT).sum())
    ok, m, n, v, uw = decode(vals)
    ok = ok & (vals != SENT)
    lanes = np.arange(128)[:, None]
    ncol = np.array([c - d for c in cols])[None, :]
    mapok = ok & (m == lanes) & (n == ncol)
    tags = sorted(set(zip(v[ok].tolist(), uw[ok].tolist())))
    return dict(tags=[list(t) for t in tags], nsent=nsent, nbad=int((~ok & (vals != SENT)).sum()), nmap_ok=int(mapok.sum()),
                ntot=int(vals.size), cols=cols)

COMPACT_COLS = [64 * (k >> 1) + 63 * (k & 1) for k in range(16)]
