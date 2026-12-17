#!/usr/bin/env python3
"""dis.py <cubin> <kernel> [filter-regex]: rows with idx, 128-bit hex word, control, disasm."""
import sys, json, base64, subprocess, os, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cubin import Cubin, w128
cub, kern = sys.argv[1], sys.argv[2]
flt = re.compile(sys.argv[3]) if len(sys.argv) > 3 else None
data = open(cub, 'rb').read()
cache = cub + '.' + kern + '.analyze.json'
if not os.path.exists(cache) or os.path.getmtime(cache) < os.path.getmtime(cub):
    args = {"cubin_b64": base64.b64encode(data).decode(), "max_rows": 4096, "kernel": kern}
    p = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mcpc.py'), 'kbox', 'call', 'sass_analyze', json.dumps(args)], capture_output=True, text=True)
    d = json.loads(p.stdout)
    json.dump(d, open(cache, 'w'))
d = json.load(open(cache))
ws = Cubin(data).words(kern)
for r in d['rows']:
    i = r['idx']
    lo, hi = ws[i]
    t = r['disasm']
    if flt and not flt.search(t): continue
    print(f"{i:4d} {i*16:05x} {hi:016x}{lo:016x} {str(r.get('control','')):<22} {t}")
