import sys, json
sys.path.insert(0, '/tmp/review2_num2')
from load import load_tag, X
from score import *
import mylaw
from fractions import Fraction
from multiprocessing import Pool
T = {t: load_tag(t, check_inputs=False) for t in ['e1', 'e3', 'e4', 'e5']}
def get(tag, name):
    cs, out, _ = T[tag]; c = [x for x in cs if x['name'] == name][0]; return c, out[name][1]
jobs = [('e1', 'c_dom_bf16', dict(term='floor')), ('e1', 'c_small_bf16', dict(term='floor')), ('e4', 'gridF_Cdom_e4m3', dict(term='floor')),
        ('e4', 'gridF_Cdom_e2m3', dict(term='floor')), ('e4', 'gridF_f16acc_f16in', dict(term='floor')), ('e3', 'sub_floor_Canchor_bf16', dict(csub='m127')),
        ('e4', 'c_small_e2m1', dict(term='floor'))]
# implement csub m127 by monkeypatch: subnormal C anchors at -127
def job(j):
    tag, name, kw = j
    c, D = get(tag, name)
    law = predict(c, P_(c))
    if kw.get('csub') == 'm127':
        Cm = np.asarray(c['C']).copy()
        # emulate: anchor -127 for subnormal C == law with xmin and F shifted for cells where C sets the anchor: do directly
        P = P_(c); out = np.zeros((128, 64), np.uint32)
        import mylaw as L
        orig = L.dec
        def dec2(code, fmt, tf32='trunc', fp8nan=True):
            d = orig(code, fmt, tf32, fp8nan)
            if fmt == 'f32' and d[0] == 'n' and d[2] and d[4] == -126 and d[2] < (1 << 23): return ('n', d[1], d[2], d[3], -127)
            return d
        L.dec = dec2
        p = predict(c, P)
        L.dec = orig
    else:
        p = predict(c, P_(c, **kw))
    d = p != law
    return name, kw, dict(hits=int((p == D).sum()), disc=int(d.sum()), law_on_disc=int((D[d] == law[d]).sum()))
with Pool(4) as pool:
    for r in pool.map(job, jobs): print(r)
# no intermediate overflow: exact
FLT_MAX = Fraction((2**24 - 1) * 2**104)
rows = []
for name in ('special_bf16', 'special_tf32'):
    c, D = get('e1', name)
    for m in range(128):
        da = [mylaw.dec(int(a), c['afmt']) for a in c['A'][m]]
        if any(d[0] != 'n' for d in da): continue
        for n in range(64):
            db = [mylaw.dec(int(b), c['bfmt']) for b in c['B'][n]]
            if any(d[0] != 'n' for d in db): continue
            dc = mylaw.dec(int(c['C'][m, n]), 'f32')
            if dc[0] != 'n': continue
            dot = sum(Fraction((-1) ** (x[1] ^ y[1]) * x[2] * y[2]) * Fraction(2) ** (x[3] + y[3]) for x, y in zip(da, db))
            cv = Fraction((-1) ** dc[1] * dc[2]) * Fraction(2) ** dc[3]
            if abs(dot) > FLT_MAX and abs(dot + cv) <= FLT_MAX:
                rows.append((name, m, n, hex(int(D[m, n])), (int(D[m, n]) & 0x7f800000) != 0x7f800000))
print('intermediate-overflow cells', len(rows), 'finite hw', sum(r[4] for r in rows))
# n2lib value() on a negative-zero code
sys.path.insert(0, X)
src = open(f'{X}/n2lib.py').read()
ns = {}
exec(src.split('# ---------------- packing')[0].replace('from kbrun import run_batch, fetch, u32s, seed_u32', '').replace('from cfglib import idesc_dense, sdesc', '').replace('from semlib import place', '').replace("P = json.load", "#").replace("CUBRAW =", "#").replace("assert hashlib", "#").replace("CUB = ", "#").replace("LO, HI = sdesc(128, 256)", ""), ns)
import math
v = ns['value'](0x8000, 'bf16'); print('n2lib.value(0x8000,bf16) =', v, 'copysign', math.copysign(1, v))
