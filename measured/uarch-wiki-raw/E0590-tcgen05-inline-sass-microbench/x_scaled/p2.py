# P2: assembled-SASS kernels (tc5x_scaled_1, gen_sem2.py): (A) ASHIFT TMEM side effect (dump A region), (B) D-init-image scale test
#     model-free: h_ss_s1(X) == h_ss(X/2), h_ts_s1(X) == h_ss(X/2), h_ts_s15(X) == h_ss(X*2^-15); (C) WS imm / WS ASHIFT traps (assembled)
import sys; sys.path.insert(0, '<scratch>/tc5/x_scaled')
from p1lib import *
P = json.load(open('tc5x_scaled_1.patches.json'))['all']
CUB = base64.b64encode(open('cub/tc5x_scaled_1.cubin', 'rb').read()).decode()
import hashlib; assert hashlib.sha256(base64.b64decode(CUB)).hexdigest() == P['sha']
DINIT = 0xffffffff
def item2(func, cfgs, imgs, dimgs, timeout=3.0):
    it = sem_item_c(CUB, func, cfgs, imgs, timeout)
    db = b''.join(d.astype('<u4').tobytes() for d in dimgs)
    it['outputs'].append({'spec': 'uint32;n=%d' % (len(db) // 4), 'seed': {'data_b64': base64.b64encode(zlib.compress(db)).decode(), 'encoding': 'zlib+b64'}, 'role': 'input', 'return': {'mode': 'none'}})
    it['plan']['steps'][0]['params'].append({'ptr': 'output', 'idx': 5})
    return it
def c2(idesc, mode, c0=0, ncols=64, sentinel=SENT, img=0, **kw):
    r = cfg(idesc, mode, ncols=ncols, sentinel=sentinel, img=img, **kw); r[13] = (c0 << 16) | ncols; return r
rng = np.random.default_rng(5802)
which = sys.argv[1]
items, metas, labels = [], [], []
if which == 'ash':
    # A region (img cols 0..31 = rel 256..287): bf16 unique rows in cols 0..7 (A[m]=[m+1,1,0..]); cols 8..31 tagged (lane<<16 | col)
    def aimg(kind):
        img = Img()
        if kind in ('bf16', 'tf32'):
            K = 16 if kind == 'bf16' else 8
            A = np.zeros((128, K), np.float32); A[:, 0] = np.arange(1, 129); A[:, 1] = 1
            B = np.zeros((256, K), np.float32); B[:, 0] = 1; B[:, 1] = 512 * np.arange(1, 257)
            pk = bf if kind == 'bf16' else tf
            place(img.s, 48 * 1024, pk(B), 128, 256)
            (ts_bf16 if kind == 'bf16' else ts_tf32)(img, A)
        else:   # e4m3 / s8: row m = byte value per lane; B = ones
            for m in range(128): img.t[m, :8] = ((m + 1) & 0x7f) * 0x01010101 if kind == 's8' else ([*range(0x08, 0x78), *range(0x88, 0x98)][m]) * 0x01010101
            img.s[48 * 1024:] = bytes([0x01 if kind == 's8' else 0x38]) * (48 * 1024)
        for l in range(128):
            for c in range(8, 64): img.t[l, c] = (l << 16) | c
        img.t[:, 128:] = 0x7f7f7f7f
        return img
    IM = [aimg('bf16'), aimg('tf32'), aimg('e4m3'), aimg('s8')]
    DZ = [np.zeros((128, 256), np.uint32)] * 4
    ID = {'bf16': idesc_dense(128, 64, 1, 1, 1), 'tf32': idesc_dense(128, 64, 1, 2, 2), 'e4m3': idesc_dense(128, 64, 1, 0, 0), 's8': idesc_dense(128, 64, 2, 1, 1)}
    IX = {'bf16': 0, 'tf32': 1, 'e4m3': 2, 's8': 3}
    plan = [('sem2_h_ts_ash', 'bf16'), ('sem2_h_ts_ash', 'tf32'), ('sem2_h_ts_ash_s1', 'bf16'), ('sem2_q_ts_ash', 'e4m3'), ('sem2_i_ts_ash', 's8'),
            ('sem2_hws_ts_ash', 'bf16'), ('sem2_h_ts_s1', 'bf16')]
    for func, kind in plan:
        cf = []
        for mode in (1, 2, 3, 4):
            cf.append((dict(t='Adump', kind=kind, mode=mode, c0=256, ncols=64), c2(ID[kind], mode, c0=256, ncols=64, img=IX[kind])))
            cf.append((dict(t='Ddump', kind=kind, mode=mode, c0=0, ncols=64), c2(ID[kind], mode, c0=0, ncols=64, img=IX[kind])))
        # A at a different TMEM column (rel 256+32): same image shifted by placing A at img cols 32..
        safe = func in ('sem2_h_ts_ash', 'sem2_h_ts_ash_s1', 'sem2_q_ts_ash', 'sem2_h_ts_s1')
        groups = [cf] if safe else [[x] for x in cf[:2]]
        for g in groups:
            items.append(item2(func, [r for _, r in g], IM, DZ, timeout=4.0)); metas.append([m for m, _ in g]); labels.append(dict(func=func, kind=kind))
    # M=128 N=256 and a_tmem at rel 288 (img col 32) for h_ts_ash
    im2 = aimg('bf16'); im2.t[:, 32:40] = im2.t[:, 0:8]; im2.t[:, 0:8] = 0x11110000 | np.arange(128, dtype=np.uint32)[:, None]
    for mode in (3, 4):
        r1 = c2(idesc_dense(128, 256, 1, 1, 1), mode, c0=256, ncols=64, img=0)
        r2 = c2(idesc_dense(128, 64, 1, 1, 1), mode, c0=256, ncols=64, img=4, a_tmem_rel=288)
        r3 = c2(idesc_dense(128, 64, 1, 1, 1), mode, c0=0, ncols=64, img=4, a_tmem_rel=288)
        items.append(item2('sem2_h_ts_ash', [r1, r2, r3], IM + [im2], DZ + [DZ[0]], timeout=4.0))
        metas.append([dict(t='Adump', kind='bf16', mode=mode, N=256, c0=256), dict(t='Adump', kind='bf16', mode=mode, arel=288, c0=256), dict(t='Ddump', kind='bf16', mode=mode, arel=288, c0=0)])
        labels.append(dict(func='sem2_h_ts_ash', kind='bf16'))
elif which == 'dinit':
    def wide(R, K): return (rng.integers(1, 128, size=(R, K)) * 2.0 ** rng.integers(-8, 9, size=(R, K)) * rng.choice([-1, 1], size=(R, K))).astype(np.float32)
    A = wide(128, 16); B = wide(256, 16)
    img = Img(); place(img.s, 0, bf(A), 128, 256); place(img.s, 48 * 1024, bf(B), 128, 256); ts_bf16(img, A); img.t[:, 128:] = 0x7f7f7f7f
    AB = (A.astype(np.float64) @ B.astype(np.float64).T)[:, :64]
    # X: random f32, full mantissa, magnitude around |AB| * 2^[-12, 12] (per element), random sign
    mag = np.abs(AB) + 1.0
    X = (mag * 2.0 ** rng.uniform(-12, 12, size=AB.shape) * rng.choice([-1, 1], size=AB.shape)).astype(np.float32)
    X[0, :8] = np.float32([2.0 ** 100, -2.0 ** 100, 2.0 ** -100, 1e-38, 3e-39, -0.0, 0.0, 1.5])
    def dimg_of(Xs):
        d = np.zeros((128, 256), np.uint32); d[:, :64] = np.asarray(Xs, np.float32).view(np.uint32); return d
    np.savez('p2_dinit_data.npz', A=A, B=B, X=X)
    runs = [('sem2_h_ss_s1', X, 's1'), ('sem2_h_ss', (X.astype(np.float64) / 2).astype(np.float32), 'plain(X/2)'),
            ('sem2_h_ts_s1', X, 's1'), ('sem2_h_ts_s15', X, 's15'), ('sem2_h_ss', (X.astype(np.float64) * 2.0 ** -15).astype(np.float32), 'plain(X*2^-15)'),
            ('sem2_h_ss', X, 'plain(X)')]
    for func, Xs, tg in runs:
        r = c2(idesc_dense(128, 64, 1, 1, 1), 1, c0=0, ncols=64, sentinel=DINIT, img=0)
        r3 = c2(idesc_dense(128, 64, 1, 1, 1), 3, c0=0, ncols=64, sentinel=DINIT, img=0)
        items.append(item2(func, [r, r3], [img], [dimg_of(Xs)], timeout=4.0)); metas.append([dict(t='dinit', tag=tg, mode=1), dict(t='dinit', tag=tg, mode=3)]); labels.append(dict(func=func, tag=tg))
elif which == 'ws':
    img = ones_img('bf16')
    for func in ('sem2_hws_ss_s1', 'sem2_hws_ts_s1'):
        for mode in (1, 2, 3):
            for M in (32, 128):
                r = c2(idesc_dense(M, 64, 1, 1, 1), mode, sentinel=F if False else 0x45400000, img=0)
                items.append(item2(func, [r], [img], [np.zeros((128, 256), np.uint32)], timeout=3.0)); metas.append([dict(t='ws', M=M, mode=mode)]); labels.append(dict(func=func))
print('items', len(items), file=sys.stderr)
tag = 'p2_' + which
res = run_sem(items, metas, tag, chunk=40)
json.dump(dict(labels=labels, metas=metas, status=[(st, D if st != 'ok' else None, T) for st, D, T in res]), open(f'{tag}_meta.json', 'w'), indent=0, default=str)
for lab, m, st in zip(labels, metas, res): print(lab, [x.get('mode') for x in m], st[0], st[1] if st[0] != 'ok' else '', st[2] if st[0] == 'ok' else '')
