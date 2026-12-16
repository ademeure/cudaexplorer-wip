"""n2lib: D-init numerics experiments on tc5x_num2_1 (gen_num2.py: sem2_{h,q,i}_{ss,ts}; mode 1 = MMA(UPT) on D-init image,
mode 3 = MMA(!UPT)). Images: A (M=128 rows) K-major no-swizzle at smem 0, B (N rows) at smem 48K, LBO=128 SBO=256.
Exact python-int accumulation models with explicit conventions (anchor of zero / subnormal operands, C truncation,
output format / rounding / overflow)."""
import sys, json, base64, zlib, pickle, hashlib, math, struct, os
import numpy as np
X = '<scratch>/tc5/x_num2'
sys.path.insert(0, '<scratch>/mcp')
sys.path.insert(0, X)
from kbrun import run_batch, fetch, u32s, seed_u32
from cfglib import idesc_dense, sdesc
from semlib import place
HERE = X

P = json.load(open(f'{X}/tc5x_num2_1.patches.json'))['all']
CUBRAW = open(f'{X}/cub/tc5x_num2_1.cubin', 'rb').read()
assert hashlib.sha256(CUBRAW).hexdigest() == P['sha']
CUB = base64.b64encode(CUBRAW).decode()
DINIT = 0xffffffff
SENT = 0x7fc0dead
LO, HI = sdesc(128, 256)

# ---------------- formats ----------------
FMT = {'e4m3': (4, 3, 7), 'e5m2': (5, 2, 15), 'e3m4': (3, 4, 3), 'e2m3': (2, 3, 1), 'e3m2': (3, 2, 3), 'e2m1': (2, 1, 1),
       'bf16': (8, 7, 127), 'f16': (5, 10, 15), 'tf32': (8, 10, 127), 'f32': (8, 23, 127)}
NB = {'e4m3': 8, 'e5m2': 8, 'e3m4': 8, 'e2m3': 6, 'e3m2': 6, 'e2m1': 4, 'bf16': 16, 'f16': 16, 'tf32': 32, 'f32': 32,
      's8': 8, 'u8': 8}
QCODE = {'e4m3': 0, 'e5m2': 1, 'e3m4': 2, 'e2m3': 3, 'e3m2': 4, 'e2m1': 5}

def decode(code, fmt, tf32_keep=10, tf32_mode='trunc'):
    """-> ('num', s, M, q, Efield, isSub) value=(-1)^s*M*2^q; or ('inf', s) / ('nan', code)."""
    code = int(code)
    if fmt == 'tf32':
        drop = 23 - tf32_keep
        if tf32_mode == 'trunc': code &= ~((1 << drop) - 1) & 0xffffffff
        elif tf32_mode == 'rne' and drop > 0:
            low = code & ((1 << drop) - 1); half = 1 << (drop - 1); base = code >> drop
            if low > half or (low == half and base & 1): base += 1
            code = (base << drop) & 0xffffffff
        eb, mb, bias = 8, 23, 127
        s = code >> 31; e = (code >> 23) & 0xff; m = code & 0x7fffff
        if e == 255: return ('nan', code) if m else ('inf', s)
        m >>= drop; mbe = tf32_keep
    else:
        eb, mb, bias = FMT[fmt]; mbe = mb
        s = (code >> (eb + mb)) & 1; e = (code >> mb) & ((1 << eb) - 1); m = code & ((1 << mb) - 1)
        if fmt in ('e4m3',) and e == 15 and m == 7: return ('nan', code)
        if fmt == 'e3m4' and e == 7 and m == 15: return ('nan', code)
        if fmt in ('e5m2', 'bf16', 'f16', 'f32') and e == (1 << eb) - 1: return ('nan', code) if m else ('inf', s)
    if e == 0: return ('num', s, m, 1 - bias - mbe, 1 - bias, True)
    return ('num', s, m | (1 << mbe), e - bias - mbe, e - bias, False)

def encode_f(v, fmt):
    """exact encode of float v into fmt (asserts exact)."""
    if fmt == 'f32': return int(np.float32(v).view(np.uint32))
    if fmt == 'tf32': return int(np.float32(v).view(np.uint32))
    if fmt == 'bf16':
        u = int(np.float32(v).view(np.uint32)); assert u & 0xffff == 0, v; return u >> 16
    if fmt == 'f16':
        h = np.float16(v); assert float(h) == v or (math.isnan(v)), v; return int(h.view(np.uint16))
    eb, mb, bias = FMT[fmt]
    s = 1 if (v < 0 or (v == 0 and math.copysign(1, v) < 0)) else 0; a = abs(v)
    if a == 0: return s << (eb + mb)
    e = math.floor(math.log2(a)); E = e + bias
    if E <= 0: m = a / 2 ** (1 - bias) * 2 ** mb; E = 0
    else: m = (a / 2 ** e - 1) * 2 ** mb
    assert m == int(m) and 0 <= m < 2 ** mb and E < 2 ** eb, (v, fmt)
    return (s << (eb + mb)) | (E << mb) | int(m)

def value(code, fmt, **kw):
    d = decode(code, fmt, **kw)
    if d[0] == 'nan': return float('nan')
    if d[0] == 'inf': return -math.inf if d[1] else math.inf
    return (-1) ** d[1] * d[2] * 2.0 ** d[3]

# ---------------- packing ----------------
def pack_row(codes, fmt):
    """one row of K codes -> bytes (32 B for one MMA of K)."""
    nb = NB[fmt]
    if nb in (8, 16, 32):
        return b''.join(int(c).to_bytes(nb // 8, 'little') for c in codes)
    out = b''
    for c0 in range(0, len(codes), 16):
        v = 0
        for i in range(16): v |= (int(codes[c0 + i]) & ((1 << nb) - 1)) << (i * nb)
        out += v.to_bytes(16 * nb // 8, 'little') + bytes(16 - 16 * nb // 8)
    return out

class Img:
    def __init__(self):
        self.s = bytearray(96 * 1024)
        self.t = np.zeros((128, 256), dtype=np.uint32)

def make_img(Acodes, afmt, Bcodes, bfmt):
    """Acodes: 128 x K, Bcodes: N x K code arrays."""
    img = Img()
    Ab = np.array([list(pack_row(r, afmt)) for r in Acodes], np.uint8)
    Bb = np.array([list(pack_row(r, bfmt)) for r in Bcodes], np.uint8)
    place(img.s, 0, Ab, 128, 256)
    place(img.s, 48 * 1024, Bb, 128, 256)
    return img

def cfg(idesc, mode, ncols=64, sentinel=DINIT, img=0, a_off=0, b_off=48 * 1024, d_rel=0, c0=0):
    return [idesc & 0xffffffff, a_off, LO, HI, b_off, LO, HI, d_rel, 256, 384, 448, 0xffffffff, mode, (c0 << 16) | ncols,
            sentinel & 0xffffffff, img]

def item(func, cfgs, imgs, dimgs, timeout=4.0):
    flat = [w for r in cfgs for w in r]
    simg = b''.join(bytes(im.s) for im in imgs)
    timg = b''.join(im.t.astype('<u4').tobytes() for im in imgs)
    db = b''.join(np.asarray(d, np.uint32).astype('<u4').tobytes() for d in dimgs)
    def seedb(b): return {'data_b64': base64.b64encode(zlib.compress(b)).decode(), 'encoding': 'zlib+b64'}
    outs = [{'spec': 'uint32;n=%d' % len(flat), 'seed': seed_u32(flat), 'role': 'input', 'return': {'mode': 'none'}},
            {'spec': 'uint32;n=%d' % (len(cfgs) * 128 * 256), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}},
            {'spec': 'uint32;n=%d' % (3 * len(cfgs)), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'full'}},
            {'spec': 'uint32;n=%d' % (len(simg) // 4), 'seed': seedb(simg), 'role': 'input', 'return': {'mode': 'none'}},
            {'spec': 'uint32;n=%d' % (len(timg) // 4), 'seed': seedb(timg), 'role': 'input', 'return': {'mode': 'none'}},
            {'spec': 'uint32;n=%d' % (len(db) // 4), 'seed': seedb(db), 'role': 'input', 'return': {'mode': 'none'}}]
    params = [{'ptr': 'output', 'idx': 0}, {'scalar': 'uint32', 'value': len(cfgs)}, {'ptr': 'output', 'idx': 1},
              {'ptr': 'output', 'idx': 2}, {'ptr': 'output', 'idx': 3}, {'ptr': 'output', 'idx': 4}, {'ptr': 'output', 'idx': 5}]
    return {'cubins': [CUB], 'func_names': [func], 'n': 1,
            'plan': {'steps': [{'kernel': 0, 'grid': [1, 1, 1], 'block': [128, 1, 1], 'smem': 98304,
                                'params': params, 'clear_outputs': False}]},
            'outputs': outs, 'eval_timeout_s': timeout}

def run(items, tag, chunk=24):
    """-> list of (status, D[ncfg,128,256] | err, T). Saves raw batch json (outputs inlined) + pickle."""
    os.makedirs(f'{X}/raw', exist_ok=True)
    res = []
    for b0 in range(0, len(items), chunk):
        part = items[b0:b0 + chunk]
        r = run_batch(part, label=tag)
        json.dump(r, open(f'{X}/raw/{tag}_{b0}.json', 'w'), default=str)
        rr = r.get('results', [])
        if len(rr) < len(part):
            rr = list(rr) + [{'ok': False, 'error': 'missing result: ' + json.dumps({k: v for k, v in r.items() if k != 'results'}, default=str)[:400]}] * (len(part) - len(rr))
        for it, x in zip(part, rr):
            ncfg = int(it['plan']['steps'][0]['params'][1]['value'])
            if not x.get('ok') or not x.get('outputs'):
                res.append(('ERR', str(x.get('error'))[:300] + ' | ' + str(x.get('error_envelope'))[:500], None)); continue
            D = np.array(u32s(fetch(x['outputs'][1])), dtype=np.uint32).reshape(ncfg, 128, 256)
            T = u32s(fetch(x['outputs'][2]))
            res.append(('ok', D, T))
    open(f'{X}/raw/{tag}_outs.pkl.z', 'wb').write(zlib.compress(pickle.dumps(res), 6))
    return res

# ---------------- exact model ----------------
def round_bits(T, q, ofmt='f32', mode='rz', ovf='max', neg0=False, ftz=False):
    """T*2^q (python int) -> bit pattern of ofmt."""
    eb, mb, bias = FMT[ofmt]
    emax = (1 << eb) - 2 - bias; emin = 1 - bias
    if T == 0: return (1 << (eb + mb)) if neg0 else 0
    s = 1 if T < 0 else 0; A = abs(T)
    e = A.bit_length() - 1 + q
    qq = (e - mb) if e >= emin else (emin - mb)          # quantum
    sh = qq - q
    if sh <= 0: m = A << (-sh); rem = 0; half = 1
    else:
        m = A >> sh; rem = A - (m << sh); half = 1 << (sh - 1)
    if mode == 'rne':
        if rem > half or (rem == half and (m & 1)): m += 1
    elif mode == 'rn_away':
        if rem >= half and sh > 0: m += 1
    if ftz and e < emin: m = 0
    if m == 0: return (s << (eb + mb)) if neg0 else 0     # underflow to zero
    # normalise after carry
    if m >> (mb + 1):
        m >>= 1; qq += 1
    E = qq + mb + bias if m >> mb else 0
    if E > (1 << eb) - 2:
        if ovf == 'inf' or mode == 'rne': return (s << (eb + mb)) | (((1 << eb) - 1) << mb)
        return (s << (eb + mb)) | (((1 << eb) - 2) << mb) | ((1 << mb) - 1)
    return (s << (eb + mb)) | (E << mb) | (m & ((1 << mb) - 1))

def cdecode(cbits, cfmt='f32'):
    if cfmt == 'f16': return decode(int(cbits) & 0xffff, 'f16')
    return decode(int(cbits), 'f32')

def model_cell(arow, brow, cbits=None, afmt='bf16', bfmt='bf16', F=25, zero_anchor='excl', sub_anchor='den',
               c_trunc=True, c_anchor=True, ofmt='f32', omode='rz', ovf='max', tf32_keep=10, neg0=False, cfmt='f32',
               nan_out=0x7fffffff, term='rz', tf32_mode='trunc', ftz=False, ftz_in=False, xmin=None, gmin=None, rz32_first=False):
    """zero_anchor: 'excl' (zero products not in max), 'den' (zero operand exponent = 1-bias), 'mbias' (= -bias),
       sub_anchor: 'den' (subnormal exponent = 1-bias) or 'act' (floor(log2|x|)).  Returns bit pattern."""
    terms = []; X = None; special = []
    def anc(d, fmt):
        if d[2] == 0:
            return None if zero_anchor == 'excl' else ((d[4]) if zero_anchor == 'den' else d[4] - 1)
        if d[5] and sub_anchor == 'act': return d[2].bit_length() - 1 + d[3]
        return d[4]
    for a, b in zip(arow, brow):
        da = decode(a, afmt, tf32_keep=tf32_keep, tf32_mode=tf32_mode)
        db = decode(b, bfmt, tf32_keep=tf32_keep, tf32_mode=tf32_mode)
        if ftz_in:
            if da[0] == 'num' and da[5]: da = ('num', da[1], 0, da[3], da[4], True)
            if db[0] == 'num' and db[5]: db = ('num', db[1], 0, db[3], db[4], True)
        if da[0] != 'num' or db[0] != 'num':
            special.append((da, db)); continue
        ea, eb_ = anc(da, afmt), anc(db, bfmt)
        if da[2] == 0 or db[2] == 0:
            if zero_anchor == 'excl': continue
            ea = ea if ea is not None else -10**6; eb_ = eb_ if eb_ is not None else -10**6
            s = ea + eb_
            X = s if X is None else max(X, s)
            continue
        s = ea + eb_
        X = s if X is None else max(X, s)
        terms.append(((-1) ** (da[1] ^ db[1]) * da[2] * db[2], da[3] + db[3]))
    if special:
        return special_cell(special, cbits, cfmt, nan_out, terms)
    cterm = None
    if cbits is not None:
        dc = cdecode(cbits, cfmt)
        if dc[0] == 'nan': return nan_out
        if dc[0] == 'inf': return (0xff800000 if dc[1] else 0x7f800000) if cfmt == 'f32' else (0xfc00 if dc[1] else 0x7c00)
        if dc[2] != 0:
            cterm = ((-1) ** dc[1] * dc[2], dc[3])
            if c_anchor:
                ec = dc[4] if not (dc[5] and sub_anchor == 'act') else dc[2].bit_length() - 1 + dc[3]
                X = ec if X is None else max(X, ec)
    if X is None: X = -10**6
    if xmin is not None: X = max(X, xmin)
    g = X - F
    if gmin is not None: g = max(g, gmin)
    tot = []
    for v, q in terms:
        if q >= g: tot.append((v, q))
        else:
            sh = g - q; av = abs(v)
            if term == 'rz': t = av >> sh
            elif term == 'rne':
                t = av >> sh; rem = av - (t << sh); h = 1 << (sh - 1)
                if rem > h or (rem == h and t & 1): t += 1
            tot.append(((t if v > 0 else -t), g))
    if cterm is not None:
        v, q = cterm
        if c_trunc and q < g:
            sh = g - q; t = abs(v) >> sh; tot.append((t if v > 0 else -t, g))
        else: tot.append(cterm)
    if not tot: return round_bits(0, 0, ofmt, omode, ovf, neg0)
    q0 = min(q for _, q in tot)
    T = sum(v << (q - q0) for v, q in tot)
    if rz32_first:
        b32 = round_bits(T, q0, 'f32', 'rz', 'inf', neg0, ftz)
        d = decode(b32, 'f32')
        if d[0] != 'num': return 0x7c00 | ((b32 >> 31) << 15)
        T, q0 = (-1) ** d[1] * d[2], d[3]
    return round_bits(T, q0, ofmt, omode, ovf, neg0, ftz)

def special_cell(special, cbits, cfmt, nan_out, terms):
    """IEEE-style: NaN if any NaN, inf*0, or +inf + -inf; else signed inf."""
    infs = set()
    for da, db in special:
        if da[0] == 'nan' or db[0] == 'nan': return nan_out
        za = da[0] == 'num' and da[2] == 0; zb = db[0] == 'num' and db[2] == 0
        if za or zb: return nan_out
        sa = da[1]; sb = db[1]
        infs.add(sa ^ sb)
    if cbits is not None:
        dc = cdecode(cbits, cfmt)
        if dc[0] == 'nan': return nan_out
        if dc[0] == 'inf': infs.add(dc[1])
    if len(infs) > 1: return nan_out
    s = infs.pop()
    return (0xff800000 if s else 0x7f800000) if cfmt == 'f32' else (0xfc00 if s else 0x7c00)

def model_D(Acodes, Bcodes, C=None, ncols=64, **kw):
    """returns uint32 [128, ncols] predicted D (f32 bits, or f16 bits in low half)."""
    out = np.zeros((128, ncols), np.uint32)
    for m in range(128):
        for n in range(ncols):
            out[m, n] = model_cell(Acodes[m], Bcodes[n], None if C is None else int(C[m, n]), **kw)
    return out

def score(hw, pred, mask=None):
    eq = (hw == pred)
    if mask is not None: eq = eq[mask]
    return int(eq.sum()), int(eq.size)

class Verdicts:
    def __init__(self, path=f'{X}/verdicts.json'):
        self.path = path
        try: self.v = json.load(open(path))
        except Exception: self.v = []
    def add(self, claim, verdict, file, cell, **extra):
        self.v = [x for x in self.v if x['claim'] != claim]
        self.v.append(dict(claim=claim, verdict=verdict, file=file, cell=cell, **extra))
        json.dump(self.v, open(self.path, 'w'), indent=1)
