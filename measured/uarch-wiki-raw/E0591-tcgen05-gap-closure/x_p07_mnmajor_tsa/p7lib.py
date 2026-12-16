"""p7lib: package p07_mnmajor_tsa (E0590). MN-major value cells with a sentinel D (!UPT) and a nonzero C (UPT), K-major
positive controls on the same smem images, and TS-A-from-TMEM value cells with a poisoned smem A.

Instruments (no rebuild):
  tc5x_num2_1 (x_num2/gen_num2.py): sem2_{h,q,i}_{ss,ts}; mode 3 = one MMA !UPT on a sentinel D, mode 1 = one MMA UPT on a
      D-init image (dimg = C).                                                       [dense kinds: bf16 f16 tf32 e4m3 u8 s8]
  tc5_sem (gen/gen_sem.py): sem_{qs,o2,o4}_ss, sem_{qs,o4}_ts; nmma=1 one MMA !UPT on sentinel D; nmma=2 !UPT then UPT.
  tc5_sem EDITED (this file, edit_sem()): k0 (the nmma=1 MMA) of sem_qs_ss/o2_ss/o4_ss set to UPT, so nmma=1 = one MMA UPT
      with C = the sentinel word (uniform f32), nmma=2 unchanged (!UPT;UPT on sentinel D).   [block-scaled mxf8 mxf4 nvf4]
  tc5x_blockscale_1 (x_blockscale/gen_bs1.py): sem_o2_ts (mxf4 TS).
Image: 96 KiB smem split into 12 regions of 8 KiB; every region holds its OWN random logical matrix:
  r0 A K-major (no swizzle, LBO 128, SBO 256), r1 B K-major, r2..r6 A MN-major {none,128B,64B,32B,mode1},
  r7..r11 B MN-major {same}. TMEM image cols 0..7 = TS A (a_tmem_rel 256), cols 128..255 = scale factors 1.0.
Values are small dyadic numbers so every sum (C + A.B) is exact in f32 / s32: any accumulation order gives the same bits.
"""
import sys, os, json, base64, zlib, hashlib, struct, math, pickle, time
import numpy as np
X = '<scratch>/tc5/x_p07_mnmajor_tsa'
sys.path.insert(0, '<scratch>/mcp')
sys.path.insert(0, X)
from kbrun import run_batch, fetch, u32s, seed_u32, gpu_spent
from mpatch_xscaled import mma_list, fields, patched
from cubin import Cubin

SMEM = 96 * 1024
REG = 8 * 1024
SENT = 0x7fc0dead
DINIT = 0xffffffff
LAYOUTS = ['none', 'sw128', 'sw64', 'sw32', 'mode1']
SWZ_FIELD = {'none': 0, 'sw128': 2, 'sw64': 4, 'sw32': 6, 'mode1': 1}
SWZ_S = {'none': 0, 'sw128': 128, 'sw64': 64, 'sw32': 32, 'mode1': 128}

def region(op, major, lay):
    if major == 'K': return 0 if op == 'A' else 1
    return (2 if op == 'A' else 7) + LAYOUTS.index(lay)

# ---------------- cubins ----------------
def _load(name):
    raw = open(f'{X}/cub/{name}.cubin', 'rb').read()
    P = json.load(open(f'{X}/{name}.patches.json'))['all']
    assert hashlib.sha256(raw).hexdigest() == P['sha'], name
    return raw
RAW = {n: _load(n) for n in ('tc5x_num2_1', 'tc5_sem', 'tc5x_blockscale_1')}

def edit_sem():
    """tc5_sem with the single-MMA path (k0: !UPT MMA not immediately followed by the UPT MMA) of qs_ss/o2_ss/o4_ss -> UPT."""
    data = RAW['tc5_sem']; log = {}
    for kern in ('sem_qs_ss', 'sem_o2_ss', 'sem_o4_ss'):
        lst = mma_list(Cubin(data), kern)
        idx = [i for i, v in lst]; neg = [fields(v)['acc_neg'] for i, v in lst]
        assert len(lst) == 3 and neg == [1, 1, 0] and idx[2] == idx[1] + 1 and idx[0] != idx[2] - 1, (kern, idx, neg)
        data, ed = patched(data, kern, lambda k, i, v, f: dict(acc='UPT') if k == 0 else None)
        log[kern] = dict(mmas=[(i, fields(v)) for i, v in lst], edits=ed)
    return data, log
RAW['tc5_sem_k0upt'], EDIT_LOG = edit_sem()
B64 = {k: base64.b64encode(v).decode() for k, v in RAW.items()}
SHA = {k: hashlib.sha256(v).hexdigest() for k, v in RAW.items()}

# ---------------- descriptors / idesc ----------------
def sdesc(lbo, sbo, version=1, base_off=0, lbo_mode=0, swizzle=0):
    lo = ((lbo >> 4) & 0x3fff) << 16
    hi = ((sbo >> 4) & 0x3fff) | ((version & 3) << 14) | ((base_off & 7) << 17) | (lbo_mode << 20) | ((swizzle & 7) << 29)
    return lo, hi
def idesc_dense(M, N, cfmt, afmt, bfmt, a_major=0, b_major=0):
    return ((cfmt & 3) << 4) | ((afmt & 7) << 7) | ((bfmt & 7) << 10) | (a_major << 15) | (b_major << 16) | \
           (((N >> 3) & 0x3f) << 17) | (((M >> 4) & 0x1f) << 24)
def idesc_bsx(M, N, afmt, bfmt, sf_fmt, a_major=0, b_major=0):
    return ((afmt & 7) << 7) | ((bfmt & 7) << 10) | (a_major << 15) | (b_major << 16) | (((N >> 3) & 0x3f) << 17) | \
           ((sf_fmt & 1) << 23) | (((M >> 4) & 0x1f) << 24)

M, N = 128, 64
# kind: family (kernel prefix), element bits, K, idesc(a_major, b_major), value set, codec, int?, sf one-code
FV = [-3.0, -2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 3.0]
KD = {
 'bf16': dict(fam='h', eb=16, K=16, idf=lambda a, b: idesc_dense(M, N, 1, 1, 1, a, b), vals=FV, isint=False),
 'f16':  dict(fam='h', eb=16, K=16, idf=lambda a, b: idesc_dense(M, N, 1, 0, 0, a, b), vals=FV, isint=False),
 'tf32': dict(fam='h', eb=32, K=8,  idf=lambda a, b: idesc_dense(M, N, 1, 2, 2, a, b), vals=FV, isint=False),
 'e4m3': dict(fam='q', eb=8,  K=32, idf=lambda a, b: idesc_dense(M, N, 1, 0, 0, a, b), vals=FV, isint=False),
 'u8':   dict(fam='i', eb=8,  K=32, idf=lambda a, b: idesc_dense(M, N, 2, 0, 0, a, b), vals=list(range(1, 16)), isint=True),
 's8':   dict(fam='i', eb=8,  K=32, idf=lambda a, b: idesc_dense(M, N, 2, 1, 1, a, b), vals=[v for v in range(-8, 9) if v], isint=True),
 'mxf8': dict(fam='qs', eb=8, K=32, idf=lambda a, b: idesc_bsx(M, N, 0, 0, 1, a, b), vals=FV, isint=False, sf=0x7f),
 'mxf4': dict(fam='o2', eb=4, K=64, idf=lambda a, b: idesc_bsx(M, N, 1, 1, 1, a, b), vals=FV, isint=False, sf=0x7f),
 'nvf4': dict(fam='o4', eb=4, K=64, idf=lambda a, b: idesc_bsx(M, N, 1, 1, 0, a, b), vals=FV, isint=False, sf=0x38),
}

# ---------------- codecs ----------------
def f32b(v): return struct.unpack('<I', struct.pack('<f', float(v)))[0]
def _mini(v, eb, mb, bias):
    s = 1 if v < 0 else 0; a = abs(v)
    if a == 0: return s << (eb + mb)
    e = math.floor(math.log2(a)); E = e + bias
    if E <= 0: m = a / 2 ** (1 - bias) * 2 ** mb; E = 0
    else: m = (a / 2 ** e - 1) * 2 ** mb
    assert m == int(m) and 0 <= m < 2 ** mb and E < 2 ** eb, (v, eb, mb)
    return (s << (eb + mb)) | (E << mb) | int(m)
def encode(kind, v):
    if kind == 'bf16': return f32b(v) >> 16
    if kind == 'f16': return int(np.float16(v).view(np.uint16))
    if kind == 'tf32': return f32b(v)
    if kind in ('e4m3', 'mxf8'): return _mini(v, 4, 3, 7)
    if kind in ('mxf4', 'nvf4'): return _mini(v, 2, 1, 1)
    if kind == 'u8': return int(v) & 0xff
    if kind == 's8': return int(v) & 0xff
def decode_tab(kind):
    """code -> value table for every code the kind can hold (for reading rival layouts out of the image)."""
    eb = KD[kind]['eb']; n = 1 << min(eb, 16)
    t = {}
    if kind == 'bf16': f = lambda c: struct.unpack('<f', struct.pack('<I', c << 16))[0]
    elif kind == 'f16': f = lambda c: float(np.uint16(c).view(np.float16))
    elif kind in ('e4m3', 'mxf8'):
        def f(c):
            s = -1.0 if c & 0x80 else 1.0; e = (c >> 3) & 15; m = c & 7
            if e == 15 and m == 7: return float('nan')
            return s * ((m / 8) * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))
    elif kind in ('mxf4', 'nvf4'):
        def f(c):
            s = -1.0 if c & 8 else 1.0; e = (c >> 1) & 3; m = c & 1
            return s * (m * 0.5 if e == 0 else (1 + m / 2) * 2.0 ** (e - 1))
    elif kind == 'u8': f = lambda c: float(c)
    elif kind == 's8': f = lambda c: float(c - 256 if c >= 128 else c)
    else: f = None
    if f is None: return None
    return np.array([f(c) for c in range(n)], np.float64)
DEC = {k: decode_tab(k) for k in KD}
def dec_codes(kind, codes):
    codes = np.asarray(codes, np.int64)
    if kind == 'tf32':
        w = (codes & 0xffffe000).astype(np.uint32)       # tf32: low 13 bits dropped
        return w.view(np.float32).astype(np.float64)
    return DEC[kind][codes]

# ---------------- address laws ----------------
def geom(kind, op, major, lay):
    """(lbo, sbo) for each operand layout (dense packing, all regions <= 8 KiB)."""
    eb, K = KD[kind]['eb'], KD[kind]['K']
    if major == 'K': return 128, 256
    S = SWZ_S[lay]
    if lay == 'none': return 128, 128 * max(1, K // 8)                # LBO = 8-k group stride, SBO = 16-B MN group stride
    if lay == 'mode1':
        sbo = 512; lbo = max(2048 if kind == 'tf32' else 0, 512 * (K // 4)); return lbo, sbo  # LBO = MN-atom, SBO = 4-k group
    sbo = 8 * S; lbo = 8 * S * max(1, K // 8); return lbo, sbo          # LBO = MN-atom stride, SBO = 8-k group stride

def swz(a, lay, bo=0):
    a = np.asarray(a, np.int64)
    if lay == 'none': return a
    if lay == 'mode1': return a ^ ((((a >> 7) - bo) & 3) << 5)
    S = SWZ_S[lay]; return a ^ ((((a >> 7) - bo) & (S // 16 - 1)) << 4)

def addr(kind, R, major, lay, start, lbo, sbo, nib_swap=False):
    """byte address [R, K] of element (r, k) and nibble index (0 low / 1 high) for 4-bit, else None."""
    eb, K = KD[kind]['eb'], KD[kind]['K']
    r = np.arange(R)[:, None] + np.zeros((1, K), np.int64); k = np.arange(K)[None, :] + np.zeros((R, 1), np.int64)
    if major == 'K':
        kb = (k * eb) // 8; nib = (k % 2) if eb == 4 else None
        if lay == 'none': a = start + (r // 8) * sbo + (r % 8) * 16 + (kb // 16) * lbo + kb % 16
        elif lay == 'mode1': a = swz(start + (r // 4) * sbo + (r % 4) * 128 + kb, lay)
        else: S = SWZ_S[lay]; a = swz(start + (r // 8) * sbo + (r % 8) * S + kb, lay)
    else:
        mb = (r * eb) // 8; nib = (r % 2) if eb == 4 else None
        if lay == 'none': a = start + (mb // 16) * sbo + (k // 8) * lbo + (k % 8) * 16 + mb % 16
        elif lay == 'mode1': a = swz(start + (mb // 128) * lbo + (k // 4) * sbo + (k % 4) * 128 + mb % 128, lay)
        else: S = SWZ_S[lay]; a = swz(start + (mb // S) * lbo + (k // 8) * sbo + (k % 8) * S + mb % S, lay)
    if nib is not None and nib_swap: nib = 1 - nib
    return a, nib

def write_op(buf, kind, codes, a, nib):
    eb = KD[kind]['eb']
    if eb == 4:
        for ai, ni, c in zip(a.ravel(), nib.ravel(), codes.ravel()):
            ai = int(ai); sh = 4 * int(ni)
            buf[ai] = (buf[ai] & ~(0xf << sh) & 0xff) | ((int(c) & 0xf) << sh)
        return
    nb = eb // 8
    for ai, c in zip(a.ravel(), codes.ravel()):
        for i in range(nb): buf[int(ai) + i] = (int(c) >> (8 * i)) & 0xff

def read_op(buf, kind, a, nib):
    eb = KD[kind]['eb']; b = np.frombuffer(bytes(buf), np.uint8).astype(np.int64)
    a = np.asarray(a); ok = (a >= 0) & (a + max(1, eb // 8) <= len(b)); a = np.where(ok, a, 0)
    if eb == 4: c = (b[a] >> (4 * nib)) & 0xf
    else:
        c = np.zeros(a.shape, np.int64)
        for i in range(eb // 8): c |= b[a + i] << (8 * i)
    return c

# ---------------- images ----------------
class Img:
    def __init__(self):
        self.s = bytearray(SMEM)
        self.t = np.zeros((128, 256), np.uint32)

def rand_codes(rng, kind, R):
    v = rng.choice(KD[kind]['vals'], size=(R, KD[kind]['K']))
    return np.vectorize(lambda x: encode(kind, x))(v).astype(np.int64)

def ts_tmem(kind, codes):
    """TMEM image cols 0..7 holding A (128 x K) per the TS-A law (section 2.7)."""
    eb, K = KD[kind]['eb'], KD[kind]['K']; t = np.zeros((128, 8), np.uint64)
    for k in range(K):
        if eb == 16: col, sh = k // 2, 16 * (k % 2)
        elif eb == 32: col, sh = k, 0
        elif eb == 8: col, sh = k // 4, 8 * (k % 4)
        else: col, sh = k // 8, 4 * (k % 8)
        t[:, col] |= (codes[:, k].astype(np.uint64) & ((1 << eb) - 1)) << sh
    return t.astype(np.uint32)

def build_kind(kind, seed):
    """one image per kind: 12 regions + TS A in TMEM + C. Returns dict with img, logical codes per region, C."""
    rng = np.random.default_rng(seed)
    img = Img(); mats = {}; geo = {}
    for op, R in (('A', M), ('B', N)):
        for major, lays in (('K', ['none']), ('MN', LAYOUTS)):
            for lay in lays:
                rg = region(op, major, lay); start = rg * REG
                lbo, sbo = geom(kind, op, major, lay)
                a, nib = addr(kind, R, major, lay, start, lbo, sbo)
                assert a.min() >= start and a.max() < start + REG, (kind, op, major, lay, a.min() - start, a.max() - start)
                flat = a.ravel() * 2 + (nib.ravel() if nib is not None else 0)
                assert len(set(flat.tolist())) == flat.size, ('overlap', kind, op, major, lay)
                c = rand_codes(rng, kind, R)
                write_op(img.s, kind, c, a, nib)
                mats[(op, major, lay)] = c; geo[(op, major, lay)] = (start, lbo, sbo)
    # read-back check (write/read inverse)
    for key, (start, lbo, sbo) in geo.items():
        op, major, lay = key; R = M if op == 'A' else N
        a, nib = addr(kind, R, major, lay, start, lbo, sbo)
        assert (read_op(img.s, kind, a, nib) == mats[key]).all(), key
    At = rand_codes(rng, kind, M)
    img.t[:, 0:8] = ts_tmem(kind, At)
    if 'sf' in KD[kind]: img.t[:, 128:256] = KD[kind]['sf'] * 0x01010101
    if KD[kind]['isint']: C = rng.integers(-1000, 1001, size=(M, N)).astype(np.int64)
    else: C = rng.integers(-60, 61, size=(M, N)).astype(np.float64)
    return dict(kind=kind, img=img, mats=mats, geo=geo, At=At, C=C)

def dot(kind, Ac, Bc):
    return dec_codes(kind, Ac) @ dec_codes(kind, Bc).T          # [M, N] exact float64 (small dyadics)

def to_bits(kind, D):
    if KD[kind]['isint']: return (np.asarray(D).astype(np.int64) & 0xffffffff).astype(np.uint32)
    return np.asarray(D, np.float64).astype(np.float32).view(np.uint32)

# ---------------- cfgs / items ----------------
def cfg_row(kind, kb, a_major, a_lay, b_major, b_lay, mode, sentinel):
    """16-word row common to gen_num2 (C[12] = mode) and gen_sem (C[12] = nmma)."""
    ga = kb['geo'][('A', a_major, a_lay)]; gb = kb['geo'][('B', b_major, b_lay)]
    alo, ahi = sdesc(ga[1], ga[2], swizzle=SWZ_FIELD[a_lay] if a_major == 'MN' else 0)
    blo, bhi = sdesc(gb[1], gb[2], swizzle=SWZ_FIELD[b_lay] if b_major == 'MN' else 0)
    idesc = KD[kind]['idf'](1 if a_major == 'MN' else 0, 1 if b_major == 'MN' else 0)
    return [idesc, ga[0], alo, ahi, gb[0], blo, bhi, 0, 256, 384, 448, 0xffffffff, mode, 64, sentinel & 0xffffffff, 0]

def seedb(b): return {'data_b64': base64.b64encode(zlib.compress(b, 6)).decode(), 'encoding': 'zlib+b64'}

def make_item(cub, func, cfgs, imgs, dimgs=None, timeout=4.0):
    flat = [w for r in cfgs for w in r]
    simg = b''.join(bytes(im.s) for im in imgs)
    timg = b''.join(im.t.astype('<u4').tobytes() for im in imgs)
    outs = [{'spec': 'uint32;n=%d' % len(flat), 'seed': seed_u32(flat), 'role': 'input', 'return': {'mode': 'none'}},
            {'spec': 'uint32;n=%d' % (len(cfgs) * 128 * 256), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}},
            {'spec': 'uint32;n=%d' % (3 * len(cfgs)), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'full'}},
            {'spec': 'uint32;n=%d' % (len(simg) // 4), 'seed': seedb(simg), 'role': 'input', 'return': {'mode': 'none'}},
            {'spec': 'uint32;n=%d' % (len(timg) // 4), 'seed': seedb(timg), 'role': 'input', 'return': {'mode': 'none'}}]
    params = [{'ptr': 'output', 'idx': 0}, {'scalar': 'uint32', 'value': len(cfgs)}, {'ptr': 'output', 'idx': 1},
              {'ptr': 'output', 'idx': 2}, {'ptr': 'output', 'idx': 3}, {'ptr': 'output', 'idx': 4}]
    if dimgs is not None:
        db = b''.join(np.asarray(d, np.uint32).astype('<u4').tobytes() for d in dimgs)
        outs.append({'spec': 'uint32;n=%d' % (len(db) // 4), 'seed': seedb(db), 'role': 'input', 'return': {'mode': 'none'}})
        params.append({'ptr': 'output', 'idx': 5})
    return {'cubins': [B64[cub]], 'func_names': [func], 'n': 1,
            'plan': {'steps': [{'kernel': 0, 'grid': [1, 1, 1], 'block': [128, 1, 1], 'smem': 98304,
                                'params': params, 'clear_outputs': False}]},
            'outputs': outs, 'eval_timeout_s': timeout}

def dimg_of(kb):
    d = np.zeros((128, 256), np.uint32); d[:, :64] = to_bits(kb['kind'], kb['C']); return d

class Verdicts:
    def __init__(self, path=f'{X}/verdicts.json'):
        self.path = path
        try: self.v = json.load(open(path))
        except Exception: self.v = []
    def add(self, claim, verdict, file, cell, **extra):
        self.v = [x for x in self.v if x['claim'] != claim]
        self.v.append(dict(claim=claim, verdict=verdict, file=file, cell=cell, **extra))
        json.dump(self.v, open(self.path, 'w'), indent=1)
