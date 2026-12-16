"""ksb.py <name> <file.cu> : build on KernelScope (propose_version or kernel_new), inline_sass all functions, save <name>.patches.json."""
import sys, json; sys.path.insert(0, '../../mcp')
from kbrun import call
name, path = sys.argv[1], sys.argv[2]
src = open(path).read()
d = call('studio', 'propose_version', {'name': name, 'source': src, 'gpu_type': 'B200'})
if not d.get('ok'):
    d2 = call('studio', 'kernel_new', {'name': name, 'source': src, 'gpu_type': 'B200'})
    if not d2.get('ok'):
        print('BUILD FAIL', json.dumps(d)[:2000], json.dumps(d2)[:2000]); sys.exit(1)
print('build ok')
p = call('studio', 'inline_sass', {'name': name, 'sb_scope': 'program+stalls', 'verify': 'inline'}, timeout=1800)
if not p.get('ok'):
    print('PATCH FAIL', json.dumps(p)[:4000]); sys.exit(1)
json.dump({'all': dict(patch_id=p['patch_id'], sha=p['cubin_sha256'])}, open(name + '.patches.json', 'w'))
print('patched', p['patch_id'], p['cubin_sha256'])
