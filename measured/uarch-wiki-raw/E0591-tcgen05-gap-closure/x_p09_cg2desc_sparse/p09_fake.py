# p09_fake.py: CPU self-test of p09_an.py: synthesize raw/p09_fake.json where every cell obeys its law (and item S1's first cell is
# perturbed as a negative control) -> the analysis must report full matches except the perturbed cell.
import sys, pickle, json, base64, zlib
sys.path.insert(0, '<scratch>/tc5/x_p09_cg2desc_sparse')
from p09lib import *
from p09lib import _T
PLAN = pickle.load(open(HERE + '/plan.pkl', 'rb'))
def enc(a): return {'data': base64.b64encode(zlib.compress(a.astype('<u4').tobytes())).decode(), 'encoding': 'zlib+b64'}
res = []
for p in PLAN:
    two = p['func'].startswith('cg2s') or p['func'].startswith('sem2c')
    Dall = np.full((len(p['cfgs']), 2 if two else 1, 128, 256), SENT, dtype=np.uint32)
    for ci, c in enumerate(p['cells']):
        D = Dall[ci]
        if c['kind'] in ('tag', 'tstag'):
            M, N = c['M'], c['N']; dcol = c['d_rel'] & 0xffff
            for m in range(M):
                for n in range(N):
                    rk, ln, cl = (m // 128, m % 128, n + dcol) if M == 256 else (m // 64, 64 * (n // (N // 2)) + m % 64, n % (N // 2) + dcol)
                    D[rk, ln, cl] = int(_T[c['exp'][m, n]]) << 16
            if p['id'] == 'S1' and ci == 0: D[0, 5, 3] = 0x3f800000
        elif c['kind'] in ('sp2', 'dense2', 'sp1', 'dense1', 'ws'):
            M, N = c['M'], c['N']
            for m in range(M):
                for n in range(N):
                    if c['kind'] == 'ws': rk, ln, cl = 0, m + M * (n // c['C']), n % c['C']
                    else: (rk, ln), cl = c['dmap'][m], n
                    v = c['ref'][m, n]
                    D[rk, ln, cl] = (int(v) & 0xffffffff) if c['isint'] else int(np.float32(v).view(np.uint32))
        elif c['kind'] == 'sfmap':
            M, N = c['M'], c['N']; rows = M // 2
            for m in range(M):
                for n in range(N):
                    rk, ln, cl = (m // 128, m % 128, n) if M == 256 else (m // 64, 64 * (n // 32) + m % 64, n % 32)
                    r_, ml = m // rows, m % rows; w = c['which']
                    code = {'SA1': 100 + r_ * 64 + ml // 32 + (c['sfa'] - 384), 'SA2': 60 + ml, 'SB1': 100 + r_ * 64 + n // 32 + (c['sfb'] - 448),
                            'SB2': 60 + 32 * (ml // 32) + n % 32}[w]
                    D[rk, ln, cl] = int(np.float32(32.0 * 2.0 ** (code - 127)).view(np.uint32))
    outs = [None, enc(Dall.reshape(-1)), enc(np.zeros(6 * len(p['cfgs']), dtype=np.uint32))]
    res.append({'ok': True, 'outputs': outs})
json.dump({'results': res, '_item_ids': [p['id'] for p in PLAN]}, open(HERE + '/raw/p09_fake.json', 'w'))
