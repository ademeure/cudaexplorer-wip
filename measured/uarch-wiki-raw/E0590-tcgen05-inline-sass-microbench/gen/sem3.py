# SEM-3: element formats with random data; swizzle K-advance and base_offset models.
import sys; sys.path.insert(0, '.')
from semrun import *
exec(open('sem2.py').read().split("tests = []")[0].split("rng = np.random")[0])
rng = np.random.default_rng(3)
SENT = 0x7fc0dead
def km_none(lbo, sbo):
    return lambda base, r, kb: base + (r // 8) * sbo + (kb // 16) * lbo + (r % 8) * 16 + kb % 16
def place_fn(img, base, R, Kb, fn, mat):
    for r in range(R):
        for kb in range(Kb):
            img[fn(base, r, kb)] = int(mat[r, kb])
def dec(code, ebits, mbits, bias):
    s = -1.0 if (code >> (ebits + mbits)) & 1 else 1.0
    e = (code >> mbits) & ((1 << ebits) - 1); m = code & ((1 << mbits) - 1)
    if e == 0: return s * m / (1 << mbits) * 2.0 ** (1 - bias)
    return s * (1 + m / (1 << mbits)) * 2.0 ** (e - bias)
FMT = {'e4m3': (4, 3, 7, 0), 'e5m2': (5, 2, 15, 1), 'e2m3': (2, 3, 1, 3), 'e3m2': (3, 2, 3, 4), 'e2m1': (2, 1, 1, 5)}
def rand_codes(fmt, R, K):
    eb, mb, bias, _ = FMT[fmt]
    nb = 1 + eb + mb
    allc = [c for c in range(1 << nb) if (fmt not in ('e4m3',) or (c & 0x7f) != 0x7f) and not (fmt == 'e5m2' and ((c >> 2) & 0x1f) == 0x1f)]
    # keep magnitudes moderate so fp32 sums are exact
    allc = [c for c in allc if abs(dec(c, eb, mb, bias)) <= 16 and (dec(c, eb, mb, bias) == 0 or abs(dec(c, eb, mb, bias)) >= 2 ** -6)]
    codes = rng.choice(allc, size=(R, K))
    vals = np.vectorize(lambda c: dec(int(c), eb, mb, bias))(codes)
    return codes.astype(np.int64), vals
def pack_bits(codes, nbits, layout):
    """codes R x K -> R x Kbytes. layouts: 'byte' (1 per byte, low bits), 'byte_hi' (high bits),
    'chunk16' (16 elements bit-packed LSB-first into the first 16*nbits/8 bytes of each 16-byte chunk)."""
    R, K = codes.shape
    if layout in ('byte', 'byte_hi'):
        sh = 0 if layout == 'byte' else 8 - nbits
        return ((codes << sh) & 0xff).astype(np.uint8)
    out = np.zeros((R, K), dtype=np.uint8)   # K elements -> K bytes (16 per 16-byte chunk)
    for r in range(R):
        for c0 in range(0, K, 16):
            bits = 0
            for i in range(16): bits |= int(codes[r, c0 + i]) << (i * nbits)
            for b in range(16 * nbits // 8): out[r, c0 + b] = (bits >> (8 * b)) & 0xff
    return out
tests = []
lo, hi = sdesc(128, 256)
def add(name, form, idesc, Am, Bm, ref, M=128, N=64, int_out=False, a_desc=(lo, hi), b_desc=(lo, hi), afn=None, bfn=None, a_off=0):
    img = Img()
    place_fn(img.s, a_off, Am.shape[0], Am.shape[1], afn or km_none(128, 256), Am)
    place_fn(img.s, 48 * 1024, Bm.shape[0], Bm.shape[1], bfn or km_none(128, 256), Bm)
    tests.append(dict(name=name, form=form, cfg=sem_cfg(idesc, a_off=a_off, a_desc=a_desc, b_desc=b_desc), img=img, ref=ref, M=M, N=N, int_out=int_out))
# fp8 / fp6 / fp4 under kind::f8f6f4, every container hypothesis for sub-byte types
for fmt in ('e4m3', 'e5m2', 'e2m3', 'e3m2', 'e2m1'):
    eb, mb, bias, code = FMT[fmt]
    ca, va = rand_codes(fmt, 128, 32); cb, vb = rand_codes(fmt, 256, 32)
    ref = va @ vb.T
    nb = 1 + eb + mb
    lays = ['byte'] if nb == 8 else ['byte', 'byte_hi', 'chunk16']
    for lay in lays:
        add(f'f8f6f4 {fmt} {lay}', 'q_ss', idesc_dense(128, 64, 1, code, code), pack_bits(ca, nb, lay), pack_bits(cb, nb, lay), ref)
# mixed formats A=e4m3, B=e2m1 (chunk16)
ca, va = rand_codes('e4m3', 128, 32); cb, vb = rand_codes('e2m1', 256, 32)
add('f8f6f4 A=e4m3 B=e2m1', 'q_ss', idesc_dense(128, 64, 1, 0, 5), pack_bits(ca, 8, 'byte'), pack_bits(cb, 4, 'chunk16'), va @ vb.T)
# f16 inputs, f32 and f16 accumulate; tf32
v = rng.integers(-3, 4, size=(128, 16)).astype(np.float32); w = rng.integers(-3, 4, size=(256, 16)).astype(np.float32)
Af = pack_elems(np.vectorize(f16_code)(v).astype(np.int64), 16); Bf = pack_elems(np.vectorize(f16_code)(w).astype(np.int64), 16)
add('f16 in f32 acc', 'h_ss', idesc_dense(128, 64, 1, 0, 0), Af, Bf, v @ w.T)
add('f16 in f16 acc (cfmt0)', 'h_ss', idesc_dense(128, 64, 0, 0, 0), Af, Bf, 'f16', )
v8 = rng.integers(-3, 4, size=(128, 8)).astype(np.float32); w8 = rng.integers(-3, 4, size=(256, 8)).astype(np.float32)
At = pack_elems(np.vectorize(tf32_code)(v8).astype(np.int64), 32); Bt = pack_elems(np.vectorize(tf32_code)(w8).astype(np.int64), 32)
add('tf32', 'h_ss', idesc_dense(128, 64, 1, 2, 2), At, Bt, v8 @ w8.T)
# tf32 low mantissa bits: are the 13 low bits of fp32 ignored?
v8b = v8 + 2.0 ** -12; At2 = pack_elems(np.vectorize(tf32_code)(v8b).astype(np.int64), 32)
add('tf32 (A has bits below tf32 mantissa)', 'h_ss', idesc_dense(128, 64, 1, 2, 2), At2, Bt, 'raw')
# int8 signed / unsigned / mixed, saturate
ia = rng.integers(-128, 128, size=(128, 32)); ib = rng.integers(-128, 128, size=(256, 32))
ua = rng.integers(0, 256, size=(128, 32)); ub = rng.integers(0, 256, size=(256, 32))
add('i8 s8 x s8', 'i_ss', idesc_dense(128, 64, 2, 1, 1), (ia & 0xff).astype(np.uint8), (ib & 0xff).astype(np.uint8), ia @ ib.T, int_out=True)
add('i8 u8 x u8', 'i_ss', idesc_dense(128, 64, 2, 0, 0), ua.astype(np.uint8), ub.astype(np.uint8), ua @ ub.T, int_out=True)
add('i8 s8 x u8', 'i_ss', idesc_dense(128, 64, 2, 1, 0), (ia & 0xff).astype(np.uint8), ub.astype(np.uint8), ia @ ub.T, int_out=True)
add('i8 u8 x s8', 'i_ss', idesc_dense(128, 64, 2, 0, 1), ua.astype(np.uint8), (ib & 0xff).astype(np.uint8), ua @ ib.T, int_out=True)
add('i8 saturate s8xs8', 'i_ss', idesc_dense(128, 64, 2, 1, 1, sat=1), (ia & 0xff).astype(np.uint8), (ib & 0xff).astype(np.uint8), ia @ ib.T, int_out=True)
add('i8 negate A (bit13)', 'i_ss', idesc_dense(128, 64, 2, 1, 1, neg_a=1), (ia & 0xff).astype(np.uint8), (ib & 0xff).astype(np.uint8), 'raw', int_out=True)
add('i8 cfmt=1 (F32)', 'i_ss', idesc_dense(128, 64, 1, 1, 1), (ia & 0xff).astype(np.uint8), (ib & 0xff).astype(np.uint8), 'raw', int_out=True)
# 128B swizzle: K-block advance by +32 B in the start address (rows are 128 B = 64 bf16)
v64 = rng.integers(-3, 4, size=(128, 64)).astype(np.float32); w64 = rng.integers(-3, 4, size=(256, 64)).astype(np.float32)
A64 = pack_elems(np.vectorize(bf16_code)(v64).astype(np.int64), 16); B64 = pack_elems(np.vectorize(bf16_code)(w64).astype(np.int64), 16)
def swz128(base, r, kb):
    a = base + (r // 8) * 1024 + (r % 8) * 128 + kb
    return a ^ (((a >> 7) & 7) << 4)
for j in range(4):
    l, h = sdesc(16, 1024, swizzle=2)
    img = Img()
    place_fn(img.s, 0, 128, 128, swz128, A64); place_fn(img.s, 48 * 1024, 256, 128, swz128, B64)
    tests.append(dict(name=f'swz128 K-block {j}: start +{32*j} B', form='h_ss',
                      cfg=sem_cfg(idesc_dense(128, 64), a_off=32 * j, a_desc=(l, h), b_off=48 * 1024 + 32 * j, b_desc=(l, h)),
                      img=img, ref=v64[:, 16 * j:16 * j + 16] @ w64[:, 16 * j:16 * j + 16].T, M=128, N=64, int_out=False))
# base_offset: matrix starts 1 row-group in (start = atom + 128*k); data laid out with the absolute-address swizzle
for k, bo in ((1, 0), (1, 1), (2, 2), (3, 3), (7, 7)):
    l, h = sdesc(16, 1024, swizzle=2, base_off=bo)
    img = Img()
    st = 128 * k
    place_fn(img.s, st, 128, 32, lambda base, r, kb: (lambda a: a ^ (((a >> 7) & 7) << 4))(base + (r // 8) * 1024 + (r % 8) * 128 + kb), A64[:, :32])
    place_fn(img.s, 48 * 1024, 256, 32, swz128, B64[:, :32])
    tests.append(dict(name=f'swz128 start=+{st} base_off={bo} (abs-addr swizzle)', form='h_ss',
                      cfg=sem_cfg(idesc_dense(128, 64), a_off=st, a_desc=(l, h), b_desc=(l, h)), img=img,
                      ref=v64[:, :16] @ w64[:, :16].T, M=128, N=64, int_out=False))
    img = Img()
    place_fn(img.s, st, 128, 32, lambda base, r, kb: base + (lambda a: a ^ (((a >> 7) & 7) << 4))((r // 8) * 1024 + (r % 8) * 128 + kb), A64[:, :32])
    place_fn(img.s, 48 * 1024, 256, 32, swz128, B64[:, :32])
    tests.append(dict(name=f'swz128 start=+{st} base_off={bo} (start-relative swizzle)', form='h_ss',
                      cfg=sem_cfg(idesc_dense(128, 64), a_off=st, a_desc=(l, h), b_desc=(l, h)), img=img,
                      ref=v64[:, :16] @ w64[:, :16].T, M=128, N=64, int_out=False))
print('tests', len(tests), file=sys.stderr)
items = [sem_item(t['form'], [t['cfg']], [t['img']], timeout=3.0) for t in tests]
import pickle, os
if os.path.exists('sem3_outs.pkl'):
    outs = pickle.load(open('sem3_outs.pkl', 'rb'))
else:
    outs = []
    for b0 in range(0, len(items), 60):
        o, raw = run_items(items[b0:b0 + 60], 'sem3'); outs += o
    pickle.dump(outs, open('sem3_outs.pkl', 'wb'))
res = []
for t, (st, D, Tm) in zip(tests, outs):
    name = t['name']
    if st != 'ok': print(f'{name:55s} {st} {D[:90]}'); res.append((name, st, str(D))); continue
    d = D[0][:128, :64]; ref = t['ref']
    if isinstance(ref, str) and ref == 'f16':
        lo16 = (d[:, :32] & 0xffff).astype(np.uint16).view(np.float16).astype(np.float32)
        hi16 = (d[:, :32] >> 16).astype(np.uint16).view(np.float16).astype(np.float32)
        inter = np.empty((128, 64), np.float32); inter[:, 0::2] = lo16; inter[:, 1::2] = hi16
        cols = np.where((D[0] != SENT).any(axis=0))[0]
        verdict = f'f16 pairs packed in {len(cols)} cols: match={np.array_equal(inter, v @ w.T)}'
    elif isinstance(ref, str):
        verdict = f'raw D[0,:3]={[hex(x) for x in d[0, :3]]} as f32 {d[0,:3].view(np.float32)} as s32 {d[0,:3].view(np.int32)}'
    else:
        got = d.view(np.int32) if t['int_out'] else d.view(np.float32)
        r = np.asarray(ref)[:128, :64]
        ok = np.array_equal(got.astype(np.float64), r.astype(np.float64))
        verdict = f'match={ok}'
        if not ok:
            nbad = int((got != r).sum()); verdict += f' ({nbad} bad; got {got[0, :3]} want {r[0, :3]})'
            if t['int_out'] and 'saturate' in name:
                verdict += f' maxabs ref {np.abs(r).max()}'
    print(f'{name:55s} {verdict}')
    res.append((name, verdict))
json.dump(res, open('sem3_result.json', 'w'), indent=1)
