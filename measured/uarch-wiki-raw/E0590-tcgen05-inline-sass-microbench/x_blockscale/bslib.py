"""bslib: block-scaled tcgen05 semantics probes on the tc5_sem instrument (patched cubin, no rebuild).
Conventions: TMEM image Img().t[lane, c] = TMEM column 256 + c. D = TMEM cols [0, N) lanes 0..127 (M=128).
A at smem 0, B at smem 48 KiB, K-major no swizzle, LBO=128 SBO=512 (4 K-chunks of 16 B per 8-row group)."""
import sys, os, json, pickle, math, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from semrun import *          # Img, sem_item, sem_cfg, run_items, np, sdesc, kbrun
HERE = os.path.dirname(os.path.abspath(__file__))   # (kbrun exports its own HERE = mcp dir; override it)
LBO, SBO = 128, 512
DESC = sdesc(LBO, SBO)
SENT = 0x7fc0dead

def idesc_bsx(M, N, afmt, bfmt, sf_fmt, a_sf_id=0, b_sf_id=0, k_size=0, neg_a=0, neg_b=0, extra=0):
    """block-scaled idesc with 3-bit a/b formats ([7,10), [10,13))."""
    return ((b_sf_id & 3) << 4) | ((afmt & 7) << 7) | ((bfmt & 7) << 10) | (neg_a << 13) | (neg_b << 14) | \
           (((N >> 3) & 0x3f) << 17) | ((sf_fmt & 1) << 23) | (((M >> 4) & 0x1f) << 24) | ((a_sf_id & 3) << 29) | \
           ((k_size & 1) << 31) | extra

# kind table: form, afmt/bfmt codes, sf_fmt default, block size (elements), nblk per MMA, K elems, row bytes, elem codec
KIND = {
    'mxf8':   dict(form='qs_ss', af=0, bf=0, sf=1, blk=32, nblk=1, K=32, rowb=32, ebits=8),
    'mxf4':   dict(form='o2_ss', af=1, bf=1, sf=1, blk=32, nblk=2, K=64, rowb=32, ebits=4),
    'nvf4':   dict(form='o4_ss', af=1, bf=1, sf=0, blk=16, nblk=4, K=64, rowb=32, ebits=4),
    'mx4x8':  dict(form='o4_ss', af=1, bf=1, sf=1, blk=16, nblk=4, K=64, rowb=32, ebits=4),   # 4X with ue8m0
}

def km_offsets(R, Kb):
    r = np.arange(R)[:, None]; kb = np.arange(Kb)[None, :]
    return (r // 8) * SBO + (kb // 16) * LBO + (r % 8) * 16 + kb % 16

def place(simg, base, mat):
    R, Kb = mat.shape
    off = km_offsets(R, Kb) + base
    a = np.frombuffer(simg, dtype=np.uint8).copy() if not isinstance(simg, bytearray) else None
    for r in range(R):
        for kb in range(Kb):
            simg[off[r, kb]] = int(mat[r, kb])

def place_fast(img, base, mat):
    R, Kb = mat.shape
    off = (km_offsets(R, Kb) + base).ravel()
    buf = np.frombuffer(img.s, dtype=np.uint8).copy()
    buf[off] = mat.ravel().astype(np.uint8)
    img.s[:] = buf.tobytes()

# ---------- element data: one-hot K block j of 1.0 (j=None: all ones) ----------
def ones_rows(kind, R, j=None, val_byte=None):
    k = KIND[kind]
    m = np.zeros((R, k['rowb']), np.uint8)
    if k['ebits'] == 8:
        one = 0x38 if val_byte is None else val_byte
        bpb = k['blk']                    # bytes per block
    else:
        one = 0x22 if val_byte is None else val_byte
        bpb = k['blk'] // 2
    if j is None: m[:, :] = one
    else: m[:, j * bpb:(j + 1) * bpb] = one
    return m

# ---------- scale codecs ----------
def ue8m0_val(c): return float('nan') if c == 0xff else 2.0 ** (c - 127)
def e4m3_val(c):
    s = -1.0 if c & 0x80 else 1.0; e = (c >> 3) & 0xf; m = c & 7
    if (c & 0x7f) == 0x7f: return float('nan')
    if e == 0: return s * m / 8 * 2.0 ** -6
    return s * (1 + m / 8) * 2.0 ** (e - 7)
E4M3_INV = {}
for _c in range(0x7f):
    E4M3_INV.setdefault(e4m3_val(_c), _c)
ONE = {1: 0x7f, 0: 0x38}           # sf_fmt -> code of 1.0

def code_of(x, sf_fmt):
    """positive scale value -> code (None if not a code value)."""
    if not (x > 0) or math.isinf(x): return None
    if sf_fmt == 1:
        l = math.log2(x)
        return int(round(l)) + 127 if abs(l - round(l)) < 1e-12 else None
    return E4M3_INV.get(x)

# ---------- SF image patterns ----------
def pat_word(pattern, lane, col, sf_fmt):
    """32-bit SF word at (lane, TMEM col)."""
    w = 0
    for b in range(4):
        if pattern == 'cb':
            c = (64 + 4 * (col % 32) + b) if sf_fmt == 1 else (1 + 4 * (col % 16) + b)
        elif pattern == 'ln':
            c = (64 + lane) if sf_fmt == 1 else (1 + lane % 64)
        elif pattern == 'lnhi':
            c = 0x38 + 8 * (lane // 64)
        else: raise ValueError(pattern)
        w |= (c & 0xff) << (8 * b)
    return w

def decode_code(code, pattern, sf_fmt):
    if code is None: return None
    if pattern == 'cb':
        if sf_fmt == 1: return ((code - 64) // 4, (code - 64) % 4)        # (col % 32, byte)
        return ((code - 1) // 4, (code - 1) % 4)                         # (col % 16, byte)
    if pattern == 'ln': return (code - 64) if sf_fmt == 1 else (code - 1)
    if pattern == 'lnhi': return (code - 0x38) // 8
    return code

def sf_image(pattern, sf_fmt, other_base_img_col, other_ncols=8):
    t = np.zeros((128, 256), np.uint32)
    for L in range(128):
        for c in range(256):
            t[L, c] = pat_word(pattern, L, 256 + c, sf_fmt)
    t[:, other_base_img_col:other_base_img_col + other_ncols] = ONE[sf_fmt] * 0x01010101
    return t

_PAT_CACHE = {}
def sf_image_c(pattern, sf_fmt, ob, on=8):
    key = (pattern, sf_fmt, ob, on)
    if key not in _PAT_CACHE: _PAT_CACHE[key] = sf_image(pattern, sf_fmt, ob, on)
    return _PAT_CACHE[key].copy()

def save_raw(raw, path):
    with open(path, 'w') as f: json.dump(raw, f)

def run_tests(tests, label, per_item=1, timeout=4.0, batch=40):
    """tests: dicts with form, cfg, img. Items of `per_item` cfgs (same form). Returns list of (status, D[128,256] or err, T)."""
    groups = []
    for t in tests:
        if groups and len(groups[-1]) < per_item and groups[-1][0]['form'] == t['form'] and not t.get('alone') and not groups[-1][0].get('alone') \
                and groups[-1][0].get('grp') == t.get('grp'):
            groups[-1].append(t)
        else: groups.append([t])
    items = [sem_item(g[0]['form'], [x['cfg'][:15] + [i] for i, x in enumerate(g)], [x['img'] for x in g], timeout=timeout) for g in groups]
    res = []
    for b0 in range(0, len(items), batch):
        r = run_batch(items[b0:b0 + batch], label=f'{label}_{b0}')
        save_raw(r, f'{HERE}/raw/{label}_{b0}.json')
        rr = r.get('results')
        if rr is None:
            print('BATCH FAILED', json.dumps(r)[:600], file=sys.stderr)
            for g in groups[b0:b0 + batch]:
                for _ in g: res.append(('BATCHFAIL', json.dumps(r)[:300], None))
            continue
        for g, x in zip(groups[b0:b0 + batch], rr):
            if not x.get('ok') or not x.get('outputs'):
                err = str(x.get('error'))[:300]
                for _ in g: res.append(('ERR', err, None))
                continue
            D = np.array(u32s(fetch(x['outputs'][1])), dtype=np.uint32).reshape(-1, 128, 256)
            T = u32s(fetch(x['outputs'][2]))
            for i, _ in enumerate(g): res.append(('ok', D[i], T[3 * i:3 * i + 3]))
    return res

os.makedirs(f'{HERE}/raw', exist_ok=True)
