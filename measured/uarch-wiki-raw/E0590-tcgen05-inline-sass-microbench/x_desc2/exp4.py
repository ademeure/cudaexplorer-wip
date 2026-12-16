# EXP4: smem-descriptor bits 14-15, 30-31, 46-48 (version), 52-60 one at a time, on ONE operand only (A-tag: bit on A's
# descriptor, B identity default; B-tag: bit on B's descriptor, A identity default), under 128B K-major and MN-major (128B).
import sys, pickle
from kcells import *
IA = img_atag16(256); IB = img_btag16(128)
BS = 8192
VARIANTS = [('base', 0, 0, 1)] + [(f'bit{b}', 1 << b, 0, 1) for b in (14, 15, 30, 31)] + \
           [('version=0', 0, 0, 0), ('version=2', 0, 0, 2), ('version=3', 0, 0, 3), ('bit48', 0, 1 << 16, 1)] + \
           [(f'bit{b}', 0, 1 << (b - 32), 1) for b in range(52, 61)]
CONF = {
    'A K sw128': lambda lo, hi, v, n: cellA(n, 2, 0, 16, 1024, img=IA, dsc=desc(16, 1024, 2, version=v, lo_or=lo, hi_or=hi), rivals={}),
    'A MN sw128': lambda lo, hi, v, n: cellA(n, 2, 0, 2048, 1024, img=IA, mn=True, dsc=desc(2048, 1024, 2, version=v, lo_or=lo, hi_or=hi), rivals={}),
    'B K sw128': lambda lo, hi, v, n: cellB(n, 2, BS, 16, 1024, img=IB, dsc=desc(16, 1024, 2, version=v, lo_or=lo, hi_or=hi), rivals={}),
    'B MN sw128': lambda lo, hi, v, n: cellB(n, 2, BS, 2048, 1024, N=128, img=IB, mn=True, dsc=desc(2048, 1024, 2, version=v, lo_or=lo, hi_or=hi), rivals={}),
}
cells = []
for cname, f in CONF.items():
    for vname, lo, hi, v in VARIANTS:
        cells.append(f(lo, hi, v, f'{cname} {vname}'))
if __name__ == '__main__':
    tag = sys.argv[1] if len(sys.argv) > 1 else 'exp4'
    if os.path.exists(f'{tag}_res.pkl'):
        res = pickle.load(open(f'{tag}_res.pkl', 'rb'))
    else:
        res = run_cells(cells, tag, tag, per_item=1, max_items=36)
        pickle.dump(res, open(f'{tag}_res.pkl', 'wb'))
    rows = analyse(cells, res, f'{tag}_result.json')
