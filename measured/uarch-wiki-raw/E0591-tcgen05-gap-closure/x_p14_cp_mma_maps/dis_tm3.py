"""dis_tm3.py: fetch the PATCHED tc5_tm3 cubin (patch 1) and sass_analyze every tm_* kernel; save dis/tc5_tm3_dis.json"""
import sys, json, base64, hashlib
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, '.')
from kbrun import get_patched_cubin, call
from gen_tm import combos, kid
art = 'tc5_tm3'
P = json.load(open(art + '.patches.json'))['all']
ks = ['tm_' + kid(*c) for c in combos()]
only = sys.argv[1].split(',') if len(sys.argv) > 1 else ks
cub, sha = get_patched_cubin(art, ks[0], P['patch_id'], P['sha'])
raw = base64.b64decode(cub)
open(f'dis/{art}_patched.cubin', 'wb').write(raw)
print('cubin bytes', len(raw), 'sha256(file)', hashlib.sha256(raw).hexdigest(), 'patch sha', sha)
out = {}
for k in only:
    out[k] = call('kbox', 'sass_analyze', {'cubin_b64': cub, 'max_rows': 6000, 'kernel': k})
    d = out[k]; print(k, len(d.get('rows', [])) if isinstance(d, dict) else d, [x for x in d.keys()] if isinstance(d, dict) else '')
json.dump(dict(sha=sha, patch=P, kernels=only, dis=out), open(f'dis/{art}_dis{"_" + sys.argv[2] if len(sys.argv) > 2 else ""}.json', 'w'))
