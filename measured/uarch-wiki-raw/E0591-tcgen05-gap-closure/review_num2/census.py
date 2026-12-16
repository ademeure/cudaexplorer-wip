import sys, json
sys.path.insert(0, '/tmp/review2_num2')
from load import load_tag, X
from score import *
import mylaw
T = {t: load_tag(t, check_inputs=False) for t in ['e1', 'e5']}
def get(tag, name):
    cs, out, _ = T[tag]; c = [x for x in cs if x['name'] == name][0]; return c, out[name][1]
R = {}
for tag, name, fmt, codes in (('e1', 'special_e5m2', 'e5m2', [0x7c, 0xfc, 0x7d, 0x7e, 0x7f, 0xfd, 0xfe, 0xff]), ('e1', 'special_e4m3', 'e4m3', [0x7f, 0xff, 0x7e, 0xfe]),
                              ('e5', 'special_e3m4', 'e3m4', [0x7f, 0xff, 0x7e])):
    c, D = get(tag, name)
    A = np.asarray(c['A']); B = np.asarray(c['B'])
    per = {}
    for code in codes:
        # cells where A row or B row contains this code, and no other special code anywhere in the row pair, and C finite
        cells = 0; out = {}
        for m in range(128):
            for n in range(64):
                ops = list(A[m]) + list(B[n])
                if code not in ops: continue
                sp = [x for x in ops if mylaw.dec(int(x), fmt)[0] != 'n']
                if any(x != code for x in sp): continue
                cb = int(c['C'][m, n]); dc = mylaw.dec(cb, 'f32')
                if dc[0] != 'n': continue
                # zero partner products for inf
                cells += 1; h = hex(int(D[m, n])); out[h] = out.get(h, 0) + 1
        per[hex(code)] = dict(cells=cells, hw=dict(sorted(out.items(), key=lambda x: -x[1])[:4]))
    R[name] = per
print(json.dumps(R, indent=1))
