# SEM-4: base_offset model; tf32 mantissa width; accumulation rounding; TS A layout in TMEM; .ws D layouts.
import sys, pickle, os; sys.path.insert(0, '.')
from semrun import *
rng = np.random.default_rng(4)
SENT = 0x7fc0dead
def km_none(lbo, sbo):
    return lambda base, r, kb: base + (r // 8) * sbo + (kb // 16) * lbo + (r % 8) * 16 + kb % 16
def place_fn(img, base, R, Kb, fn, mat):
    for r in range(R):
        for kb in range(Kb):
            img[fn(base, r, kb)] = int(mat[r, kb])
lo, hi = sdesc(128, 256)
tests = []
def add(name, form, cfg, img, check):
    tests.append(dict(name=name, form=form, cfg=cfg, img=img, check=check))
bf = lambda x: pack_elems(np.vectorize(bf16_code)(x).astype(np.int64), 16)
v64 = rng.integers(-3, 4, size=(128, 64)).astype(np.float32); w64 = rng.integers(-3, 4, size=(256, 64)).astype(np.float32)
A64, B64 = bf(v64), bf(w64)
def eq(ref):
    return lambda d: (np.array_equal(d[:128, :64].view(np.float32), np.asarray(ref, np.float32)[:128, :64]), None)
# 1) base_offset hypotheses. start = 128*k inside a 1024-aligned atom; 'row' term of the XOR modified by bo
for k, bo in ((0, 1), (0, 2), (1, 1), (2, 2), (3, 3), (1, 7), (0, 4)):
    for hyp in ('sub', 'add', 'xor'):
        def fn(base, r, kb, k=k, bo=bo, hyp=hyp):
            a = base + (r // 8) * 1024 + (r % 8) * 128 + kb
            row = (a >> 7) & 7
            row2 = {'sub': (row - bo) & 7, 'add': (row + bo) & 7, 'xor': row ^ bo}[hyp]
            return a ^ (row2 << 4)
        img = Img(); place_fn(img.s, 128 * k, 128, 32, fn, A64[:, :32])
        l, h = sdesc(16, 1024, swizzle=2, base_off=bo)
        def fnb(base, r, kb):
            a = base + (r // 8) * 1024 + (r % 8) * 128 + kb
            return a ^ (((a >> 7) & 7) << 4)
        place_fn(img.s, 48 * 1024, 256, 32, fnb, B64[:, :32])
        lb, hb = sdesc(16, 1024, swizzle=2)
        add(f'base_off={bo} start=+{128*k} hyp={hyp}', 'h_ss', sem_cfg(idesc_dense(128, 64), a_off=128 * k, a_desc=(l, h), b_desc=(lb, hb)), img,
            eq(v64[:, :16] @ w64[:, :16].T))
# 2) tf32 mantissa width: A = v + 2^-p (|v| in 1..3), B small ints
v8 = rng.integers(1, 4, size=(128, 8)).astype(np.float32) * rng.choice([-1, 1], size=(128, 8)).astype(np.float32)
w8 = rng.integers(-3, 4, size=(256, 8)).astype(np.float32)
tf = lambda x: pack_elems(np.vectorize(tf32_code)(x).astype(np.int64), 32)
for p in (10, 11, 12, 13, 14, 16, 18, 20, 22):
    va = (v8 + np.sign(v8) * np.float32(2.0 ** -p)).astype(np.float32)
    img = Img(); place_fn(img.s, 0, 128, 32, km_none(128, 256), tf(va)); place_fn(img.s, 48 * 1024, 256, 32, km_none(128, 256), tf(w8))
    def chk(d, va=va):
        got = d[:128, :64].view(np.float32).astype(np.float64)
        full = va.astype(np.float64) @ w8.astype(np.float64).T
        trunc = {}
        for mb in (10, 11, 12, 13, 14, 16, 23):
            vt = np.frombuffer(va.astype(np.float32).tobytes(), np.uint32) & np.uint32(~((1 << (23 - mb)) - 1) & 0xffffffff)
            vt = vt.view(np.float32).reshape(va.shape).astype(np.float64)
            trunc[mb] = np.array_equal(got, (vt @ w8.astype(np.float64).T)[:, :64])
        return (None, f'matches mantissa-truncation width: {[mb for mb, ok in trunc.items() if ok]}')
    add(f'tf32 A=v+2^-{p}', 'h_ss', sem_cfg(idesc_dense(128, 64, 1, 2, 2), a_desc=(lo, hi), b_desc=(lo, hi)), img, chk)
# 3) bf16 accumulation rounding with wide-range values (exact sum needs > 24 bits)
vb = (rng.integers(1, 128, size=(128, 16)) * 2.0 ** rng.integers(-8, 9, size=(128, 16)) * rng.choice([-1, 1], size=(128, 16))).astype(np.float32)
wb = (rng.integers(1, 128, size=(256, 16)) * 2.0 ** rng.integers(-8, 9, size=(256, 16)) * rng.choice([-1, 1], size=(256, 16))).astype(np.float32)
img = Img(); place_fn(img.s, 0, 128, 32, km_none(128, 256), bf(vb)); place_fn(img.s, 48 * 1024, 256, 32, km_none(128, 256), bf(wb))
def chk_round(d):
    got = d[:128, :64].view(np.float32).astype(np.float64)
    ex = (vb.astype(np.float64) @ wb.astype(np.float64).T)[:, :64]
    rn = ex.astype(np.float32).astype(np.float64)
    rz = np.where(np.abs(rn) > np.abs(ex), np.nextafter(rn.astype(np.float32), np.float32(0)).astype(np.float64), rn)
    return (None, f'==RN {int((got == rn).sum())}/8192, ==RZ {int((got == rz).sum())}/8192, |err| max ulps {np.abs((got - ex) / np.spacing(np.abs(ex).astype(np.float32))).max():.3f}')
add('bf16 wide-range rounding', 'h_ss', sem_cfg(idesc_dense(128, 64), a_desc=(lo, hi), b_desc=(lo, hi)), img, chk_round)
# 4) TS A layout: A (128 x 16 bf16) in TMEM cols 256.. (image cols 0..). hypotheses: lane m, col k//2, low half = even k
vt = rng.integers(-3, 4, size=(128, 16)).astype(np.float32)
codes = np.vectorize(bf16_code)(vt).astype(np.uint32)
for hyp in ('lane=m,col=k/2,lo=even', 'lane=m,col=k/2,lo=odd'):
    img = Img()
    for m in range(128):
        for c in range(8):
            e0, e1 = codes[m, 2 * c], codes[m, 2 * c + 1]
            img.t[m, c] = (e0 | (e1 << 16)) if hyp.endswith('even') else (e1 | (e0 << 16))
    place_fn(img.s, 48 * 1024, 256, 32, km_none(128, 256), bf(w64[:, :16]))
    add(f'TS A {hyp}', 'h_ts', sem_cfg(idesc_dense(128, 64), a_tmem_rel=256, b_desc=(lo, hi)), img, eq(vt @ w64[:, :16].T))
# TS with M=64: which lanes hold A rows? fill lanes 0-15,32-47.. with rows 0..63 (hyp) and others with garbage
img = Img()
for m in range(64):
    ln = (m // 16) * 32 + m % 16
    for c in range(8): img.t[ln, c] = codes[m, 2 * c] | (codes[m, 2 * c + 1] << 16)
for ln in range(128):
    if (ln % 32) >= 16:
        for c in range(8): img.t[ln, c] = 0x7f807f80   # +inf pairs: poison if read
place_fn(img.s, 48 * 1024, 256, 32, km_none(128, 256), bf(w64[:, :16]))
def chk_m64(d):
    f = d.view(np.float32); lane_of = [(m // 16) * 32 + m % 16 for m in range(64)]
    return (np.array_equal(f[lane_of, :64], (vt[:64] @ w64[:, :16].T)[:, :64]), None)
add('TS A M=64 rows in lanes (m//16)*32+m%16', 'h_ts', sem_cfg(idesc_dense(64, 64), a_tmem_rel=256, b_desc=(lo, hi)), img, chk_m64)
# 5) .ws D layouts: M=32/64/128 x N=64, sentinel map
for M in (32, 64, 128):
    img = Img(); place_fn(img.s, 0, 128, 32, km_none(128, 256), A64[:, :32]); place_fn(img.s, 48 * 1024, 256, 32, km_none(128, 256), B64[:, :32])
    ref = v64[:, :16] @ w64[:, :16].T
    def chk_ws(d, M=M, ref=ref):
        w = d != SENT; f = d.view(np.float32)
        lanes = np.where(w.any(axis=1))[0]; cols = np.where(w.any(axis=0))[0]
        # locate each row m of the reference
        found = {}
        for m in range(M):
            for ln in lanes:
                for c0 in (0, 64, 128, 192):
                    if c0 + 64 <= 256 and np.array_equal(f[ln, c0:c0 + 64], ref[m, :64]): found[m] = (int(ln), c0)
        return (None, f'lanes {list(lanes[:4])}..{lanes.max() if len(lanes) else None} n={len(lanes)} cols {cols.min() if len(cols) else None}..{cols.max() if len(cols) else None} rows found {len(found)}/{M}: ' + str(list(found.items())[:6]) + ' ... ' + str(list(found.items())[-3:]))
    add(f'.ws D layout M={M} N=64', 'hws_ss', sem_cfg(idesc_dense(M, 64), a_desc=(lo, hi), b_desc=(lo, hi)), img, chk_ws)
print('tests', len(tests), file=sys.stderr)
items = [sem_item(t['form'], [t['cfg']], [t['img']], timeout=3.0) for t in tests]
if os.path.exists('sem4_outs.pkl'): outs = pickle.load(open('sem4_outs.pkl', 'rb'))
else:
    outs = []
    for b0 in range(0, len(items), 60):
        o, raw = run_items(items[b0:b0 + 60], 'sem4'); outs += o
    pickle.dump(outs, open('sem4_outs.pkl', 'wb'))
res = []
for t, (st, D, Tm) in zip(tests, outs):
    if st != 'ok': print(f"{t['name']:50s} {st} {D[:90]}"); res.append((t['name'], st)); continue
    ok, msg = t['check'](D[0])
    print(f"{t['name']:50s} {'' if ok is None else ('PASS' if ok else 'fail')} {msg or ''}")
    res.append((t['name'], ok, msg))
json.dump(res, open('sem4_result.json', 'w'), indent=1, default=str)
