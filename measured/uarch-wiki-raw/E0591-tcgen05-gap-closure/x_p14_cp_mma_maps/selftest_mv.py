"""selftest_mv.py: CPU self-test of the mv decode/scoring path: synthesize the outputs the law predicts (and one corrupted cell),
run an_mv.py on them; correct cells must score 0 mismatches, negative-control laws > 0, the corrupted cell > 0."""
import sys, json, base64, zlib, struct, subprocess
import numpy as np
sys.path.insert(0, '.')
from p14cfg import MAP_CELLS
from mvlib import expected
from gen_mv import STRIDE, STLIST
cells = MAP_CELLS[:6] + [MAP_CELLS[8], MAP_CELLS[14], MAP_CELLS[19], MAP_CELLS[23], MAP_CELLS[29]]
W = np.zeros(STRIDE * len(cells), dtype=np.uint32)
for s, (v, mode, rel) in enumerate(cells):
    er, cl = expected(v, rel)
    if s == 3: er = er.copy(); er[5, 2] ^= 1          # corrupt one LD register in cell 3
    O = W[s * STRIDE:(s + 1) * STRIDE]
    O[:16384] = er.reshape(-1); O[16384] = 0; O[16385] = len(cl)
    for k, ((l, c), val) in enumerate(cl.items()): O[STLIST + 2 * k] = (l << 16) | c; O[STLIST + 2 * k + 1] = val
ent = {'data': base64.b64encode(zlib.compress(W.tobytes())).decode(), 'encoding': 'zlib+b64'}
json.dump(dict(keys=[dict(item='M1', cells=cells)], raw=dict(results=[dict(ok=True, outputs=[ent])])), open('selftest/raw_self.json', 'w'))
