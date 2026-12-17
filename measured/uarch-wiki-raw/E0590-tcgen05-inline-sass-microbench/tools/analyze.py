#!/usr/bin/env python3
"""analyze.py <cubin> [kernel] -> prints rows: idx pc ctrl text ; saves json beside."""
import json, base64, subprocess, sys, os
cub = sys.argv[1]; kern = sys.argv[2] if len(sys.argv) > 2 else None
args = {"cubin_b64": base64.b64encode(open(cub, 'rb').read()).decode(), "max_rows": 4096}
if kern: args["kernel"] = kern
p = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), 'mcpc.py'), 'kbox', 'call', 'sass_analyze', json.dumps(args)], capture_output=True, text=True)
out = p.stdout
try:
    d = json.loads(out)
except Exception:
    print(out[:3000]); print(p.stderr[:2000]); sys.exit(1)
json.dump(d, open(cub + '.analyze.json', 'w'), indent=1)
if not d.get('ok', True) and 'rows' not in d:
    print(json.dumps(d)[:3000]); sys.exit(1)
rows = d.get('rows') or d.get('instructions') or []
if rows and isinstance(rows[0], dict):
    print('keys:', list(rows[0].keys()))
for r in rows:
    if isinstance(r, dict):
        print(r.get('idx', ''), r.get('pc', r.get('offset', '')), r.get('span', r.get('ctrl', '')), r.get('text', r.get('sass', '')))
    else:
        print(r)
