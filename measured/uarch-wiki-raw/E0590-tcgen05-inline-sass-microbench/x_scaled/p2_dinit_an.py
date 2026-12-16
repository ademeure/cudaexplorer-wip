# model-free check: MMA(imm s, D_old = X) == MMA(plain, D_old = X*2^-s) bit-for-bit, where X*2^-s is exact in f32.
import json, pickle, zlib, struct
import numpy as np
meta = json.load(open('p2_dinit_meta.json')); res = pickle.loads(zlib.decompress(open('raw/p2_dinit_outs.pkl.z', 'rb').read()))
dat = np.load('p2_dinit_data.npz'); X = dat['X'].astype(np.float32); A, B = dat['A'], dat['B']
AB = (A.astype(np.float64) @ B.astype(np.float64).T)[:, :64]
R = {}
for lab, ms, (st, D, T) in zip(meta['labels'], meta['metas'], res):
    if st != 'ok': print(lab, 'ERR', D); continue
    R[(lab['func'], lab['tag'])] = (D[0][:, :64].copy(), D[1][:, :64].copy())
def exact_scaled(s):
    Y = (X.astype(np.float64) * 2.0 ** -s)
    return Y.astype(np.float32).astype(np.float64) == Y
out = {}
for (fs, ts, fp, tp, s) in (('sem2_h_ss_s1', 's1', 'sem2_h_ss', 'plain(X/2)', 1), ('sem2_h_ts_s1', 's1', 'sem2_h_ss', 'plain(X/2)', 1),
                            ('sem2_h_ts_s15', 's15', 'sem2_h_ss', 'plain(X*2^-15)', 15)):
    a, b = R[(fs, ts)][0], R[(fp, tp)][0]
    ex = exact_scaled(s)
    eq = (a == b)
    out[f'{fs}(X) vs {fp}({tp})'] = dict(cells=int(eq.size), equal=int(eq.sum()), exact_cells=int(ex.sum()), equal_on_exact=int(eq[ex].sum()),
                                        mismatch_on_exact=[(int(i), int(j), hex(int(a[i, j])), hex(int(b[i, j])), float(X[i, j])) for i, j in np.argwhere(~eq & ex)[:6]],
                                        mismatch_on_inexact=[(int(i), int(j), hex(int(a[i, j])), hex(int(b[i, j])), float(X[i, j])) for i, j in np.argwhere(~eq & ~ex)[:6]])
    print(f'{fs}(X) vs {fp}({tp}):', {k: v for k, v in out[f"{fs}(X) vs {fp}({tp})"].items()})
# plain(X) vs exact sum (sanity: accumulate model) and mode-3 (imm on !UPT) == AB exactly
for key, (m1, m3) in R.items():
    f3 = m3.view(np.float32).astype(np.float64)
    out[f'{key[0]} {key[1]} mode3==AB'] = bool(np.array_equal(f3, AB.astype(np.float32).astype(np.float64)))
    print(key, 'mode3 (MOD !UPT) == AB exactly:', out[f'{key[0]} {key[1]} mode3==AB'])
# how often is the s=1 result different from RN/RZ of the exact sum (informative)
f = R[('sem2_h_ss_s1', 's1')][0].view(np.float32).astype(np.float64)
exact = AB + X.astype(np.float64) / 2
rn = exact.astype(np.float32).astype(np.float64)
print('s1: == RN(exact) in', int((f == rn).sum()), '/ 8192 ; == exact (representable) in', int((f == exact).sum()))
out['s1_vs_RN_exact'] = int((f == rn).sum())
json.dump(out, open('p2_dinit_result.json', 'w'), indent=0)
# mode 3 (MOD with !UPT) vs the plain kernel's mode 3 (plain !UPT): identical => imm has no effect without accumulate
ref3 = R[('sem2_h_ss', 'plain(X)')][1]
for key, (m1, m3) in R.items():
    out[f'{key[0]} {key[1]} mode3==plain_mode3'] = bool(np.array_equal(m3, ref3))
    print(key, 'mode3 == plain h_ss mode3 (bitwise):', out[f'{key[0]} {key[1]} mode3==plain_mode3'])
json.dump(out, open('p2_dinit_result.json', 'w'), indent=0)
