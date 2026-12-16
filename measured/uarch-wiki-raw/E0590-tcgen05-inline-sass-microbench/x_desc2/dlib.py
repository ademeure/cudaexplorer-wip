"""dlib: address-tag instrument for tcgen05 smem-descriptor / TMEM-address semantics (x_desc2).

Idea: fill the operand under test with TAGS (each 2-byte bf16 slot, 4-byte tf32 slot, or byte carries a code that
identifies its own image address), make the other operand a one-hot 'identity' in the known-good layout
(K-major, no swizzle, LBO 128, SBO 256), so that D[m,n] = A[m, n%K] (A-tag) or D[m,n] = B[n, m%K] (B-tag).
Decoding D gives the byte address the hardware read for every logical (row, k) -> compared with the byte-exact
descriptor model (and rivals) -> mismatch counts. The value gate can fail: every rival is scored the same way.
"""
import sys, os, json, time
import numpy as np
HERE_X = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE_X)
from semrun import *

SENT = 0x7fc0dead
SMEM = 96 * 1024

# ---------------- tag codecs ----------------
# bf16: slot s (byte 2s) -> a finite normal bf16 code != +-1.0
_T16 = np.array([c for c in range(65536) if 1 <= ((c >> 7) & 0xff) <= 254 and (c & 0x7fff) != 0x3f80], dtype=np.uint32)
T16 = _T16[:SMEM // 2]
INV16 = np.full(65536, -1, dtype=np.int64); INV16[T16] = np.arange(len(T16))
# tf32: slot s (byte 4s) -> 19-bit code (sign, exp 1..254, 10-bit mant) != +-1.0, stored as f32 bits code<<13
_T19 = np.array([c for c in range(1 << 19) if 1 <= ((c >> 10) & 0xff) <= 254 and (c & 0x3ffff) != (127 << 10)], dtype=np.uint32)
T19 = _T19[:SMEM // 4]
INV19 = np.full(1 << 19, -1, dtype=np.int64); INV19[T19] = np.arange(len(T19))

def tag_bytes16():
    return T16.astype('<u2').tobytes()
def tag_bytes32():
    return (T19 << 13).astype('<u4').tobytes()

def dec16(dw):
    """D words (f32 bits) -> byte address (-1 = not a tag, -2 = zero, -3 = 1.0, -4 = sentinel)."""
    dw = np.asarray(dw, dtype=np.uint32)
    idx = INV16[dw >> 16]
    out = np.where(((dw & 0xffff) == 0) & (idx >= 0), idx * 2, -1)
    out = np.where(dw == 0, -2, out); out = np.where(dw == 0x3f800000, -3, out); out = np.where(dw == SENT, -4, out)
    return out
def dec32(dw):
    dw = np.asarray(dw, dtype=np.uint32)
    idx = INV19[dw >> 13]
    out = np.where(((dw & 0x1fff) == 0) & (idx >= 0), idx * 4, -1)
    out = np.where(dw == 0, -2, out); out = np.where(dw == 0x3f800000, -3, out); out = np.where(dw == SENT, -4, out)
    return out

# ---------------- address models ----------------
SWZ_S = {0: 0, 2: 128, 4: 64, 6: 32}
def swz_phys(a, S, bo=0, rel=None):
    """CUTLASS Swizzle<log2(S/16),4,3> with base_offset 'sub' law: phase = ((a>>7) - bo) & (S/16-1)."""
    a = np.asarray(a, dtype=np.int64)
    if S == 0: return a
    src = a if rel is None else a - rel
    ph = ((src >> 7) - bo) & (S // 16 - 1)
    return a ^ (ph << 4)

def kmaj(start, R, K, eb, lbo, sbo, swz=0, bo=0, rel=None):
    """byte address of element (r, k) (low byte) for a K-major operand: R x K elements of eb bytes."""
    r = np.arange(R)[:, None]; kb = (np.arange(K) * eb)[None, :]
    S = SWZ_S[swz]
    if S == 0:
        return start + (r // 8) * sbo + (kb // 16) * lbo + (r % 8) * 16 + kb % 16
    a = start + (r // 8) * sbo + (r % 8) * S + kb % S + (kb // S) * lbo
    return swz_phys(a, S, bo, rel)

def mnmaj(start, R, K, eb, lbo, sbo, swz=0, bo=0):
    """MN-major operand (R = M or N along MN, K). no swizzle: core = 8 k-rows x 16 B; LBO = K-group (8 k) stride,
    SBO = MN 16-B group stride. swizzled S: atom = 8 k-rows x S bytes along MN; LBO = MN atom stride, SBO = K-group stride."""
    mb = (np.arange(R) * eb)[:, None]; k = np.arange(K)[None, :]
    S = SWZ_S[swz]
    if S == 0:
        return start + (mb // 16) * sbo + (k // 8) * lbo + (k % 8) * 16 + mb % 16
    a = start + (mb // S) * lbo + (k // 8) * sbo + (k % 8) * S + mb % S
    return swz_phys(a, S, bo)

# ---------------- image builders ----------------
ONE16 = 0x3f80
def ident_codes(R, K, one, shift=0):
    """one-hot R x K: [r, k] = one iff k == (r + shift) % K."""
    c = np.zeros((R, K), dtype=np.int64)
    c[np.arange(R), (np.arange(R) + shift) % K] = one
    return c

def put_elems(buf, addr, codes, eb):
    """write element codes (R x K) at byte addresses addr (R x K) into bytearray buf."""
    a = np.asarray(addr).ravel(); c = np.asarray(codes).ravel()
    for i in range(eb):
        for ai, ci in zip(a, c):
            buf[int(ai) + i] = (int(ci) >> (8 * i)) & 0xff

def zero_region(buf, lo, hi):
    buf[lo:hi] = bytes(hi - lo)

DLO, DHI = sdesc(128, 256)   # identity operand descriptor

def lane_of_row(M, m):
    if M == 128: return m
    if M == 64: return 32 * (m // 16) + m % 16
    raise ValueError(M)

# ---------------- generic cells ----------------
class Cell:
    def __init__(self, name, form, cfg, img, M, N, K, eb, tagged, model, rivals=None, dec='16', lane_map=None, ncols=None, info=None):
        self.name, self.form, self.cfg, self.img = name, form, cfg, img
        self.M, self.N, self.K, self.eb, self.tagged, self.model = M, N, K, eb, tagged, model
        self.rivals = rivals or {}; self.dec = dec; self.lane_map = lane_map; self.info = info or {}

def observed(cell, D):
    """observed byte address map of the tagged operand: A -> [M, K], B -> [N, K]."""
    dec = dec16 if cell.dec == '16' else dec32
    M, N, K = cell.M, cell.N, cell.K
    lanes = cell.lane_map if cell.lane_map is not None else np.array([lane_of_row(M, m) for m in range(M)])
    if cell.tagged == 'A':
        # D[m, n] = A[m, n % K] (identity B: B[n,k]=1 iff k == n%K); use cols 0..K-1, others as replication check
        obs = dec(D[lanes][:, :K])
        rep = dec(D[lanes][:, :N]).reshape(M, N // K, K) if N % K == 0 else None
        consistent = bool(rep is None or (rep == rep[:, :1, :]).all())
        return obs, consistent
    else:
        # D[m, n] = B[n, m % K] (identity A: A[m,k]=1 iff k == m%K)
        Dl = dec(D[lanes][:, :N])          # [M, N]
        obs = Dl[:K, :].T                  # [N, K] from rows m = k
        reps = Dl.reshape(M // K, K, N)
        consistent = bool((reps == reps[:1]).all())
        return obs, consistent

def score(cell, D):
    obs, cons = observed(cell, D)
    model = np.asarray(cell.model)
    r = dict(name=cell.name, n=int(obs.size), match=int((obs == model).sum()), consistent=cons,
             nontag=int((obs < 0).sum()))
    r['rivals'] = {k: int((obs == np.asarray(v)).sum()) for k, v in cell.rivals.items()}
    bad = np.argwhere(obs != model)
    r['first_bad'] = [(int(i), int(j), int(obs[i, j]), int(model[i, j])) for i, j in bad[:6]]
    return r, obs

def run_cells(cells, label, raw_prefix, per_item=1, timeout=3.0, max_items=40):
    """run cells; per_item cfgs grouped per item (same form). returns list of (status, D or msg) aligned with cells."""
    groups = []
    i = 0
    while i < len(cells):
        g = [cells[i]]; i += 1
        while len(g) < per_item and i < len(cells) and cells[i].form == g[0].form:
            g.append(cells[i]); i += 1
        groups.append(g)
    items = []
    for g in groups:
        cfgs = []; imgs = []; ids = {}
        for j, c in enumerate(g):
            if id(c.img) not in ids: ids[id(c.img)] = len(imgs); imgs.append(c.img)
            cf = list(c.cfg); cf[15] = ids[id(c.img)]; cfgs.append(cf)
        items.append(sem_item(g[0].form, cfgs, imgs, timeout=timeout))
    res = []
    for b0 in range(0, len(items), max_items):
        outs, raw = run_items(items[b0:b0 + max_items], label, raw_path=f'{HERE_X}/raw/{raw_prefix}_{b0 // max_items}.json')
        for g, (st, D, T) in zip(groups[b0:b0 + max_items], outs):
            for j, c in enumerate(g):
                res.append(('ok', D[j]) if st == 'ok' else ('ERR', D))
    return res

def verdict_add(claim, verdict, file, cell, extra=None):
    fn = os.path.join(HERE_X, 'verdicts.json')
    V = json.load(open(fn)) if os.path.exists(fn) else []
    V = [v for v in V if not (v['claim'] == claim)]
    d = dict(claim=claim, verdict=verdict, file=file, cell=cell, t=time.strftime('%H:%M:%S'))
    if extra: d.update(extra)
    V.append(d)
    json.dump(V, open(fn, 'w'), indent=1)

# ---------------- 8-bit digit tags (two runs: d0, d1) ----------------
# i8 (u8 x u8, S32 accumulate): digit = byte value 0..255; addr = d0 + 256*d1
# e4m3: digit base 251 -> code table E4C (finite, nonzero, distinct values)
E4C = np.array(list(range(0x01, 0x7f)) + list(range(0x81, 0xff)), dtype=np.int64)[:251]
def e4m3_val(c):
    c = np.asarray(c, dtype=np.int64); s = np.where(c & 0x80, -1.0, 1.0); e = (c >> 3) & 0xf; m = c & 7
    return s * np.where(e == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e.astype(np.float64) - 7))
E4V = e4m3_val(E4C).astype(np.float32)
_E4INV = {int(v): i for i, v in enumerate(E4V.view(np.uint32))}
def digit_bytes(kind, d):
    a = np.arange(SMEM)
    if kind == 'u8': return (((a >> (8 * d)) & 0xff).astype(np.uint8)).tobytes()
    dig = (a % 251) if d == 0 else ((a // 251) % 251)   # unique for addr < 63001
    return E4C[dig].astype(np.uint8).tobytes()
def dec_digit(kind, dw):
    dw = np.asarray(dw, dtype=np.uint32)
    if kind == 'u8':
        return np.where(dw <= 255, dw.astype(np.int64), -1)
    return np.vectorize(lambda w: _E4INV.get(int(w), -1))(dw).astype(np.int64)
def combine_digits(kind, a0, a1):
    base = 256 if kind == 'u8' else 251
    return np.where((a0 >= 0) & (a1 >= 0), a0 + base * a1, -1)
