"""build_clk.py <artifact> <gpu_type>: plain nvcc build of clk.cu on KernelScope, fetch the cubin, save <artifact>.cubin + _build.json."""
import sys, json, time, base64, hashlib
sys.path.insert(0, '<scratch>/mcp')
from kbrun import call
name, gt = sys.argv[1], sys.argv[2]
src = open('clk.cu').read()
def busy(d): return 'parallel-operation limit' in json.dumps(d)[:2000] or d.get('code') == 'busy'
for t in range(100):
    d = call('studio', 'kernel_new', {'name': name, 'source': src, 'gpu_type': gt})
    if busy(d): time.sleep(20); continue
    if not d.get('ok'):
        d = call('studio', 'propose_version', {'name': name, 'source': src, 'gpu_type': gt})
        if busy(d): time.sleep(20); continue
    break
json.dump(d, open(name + '_build.json', 'w'), indent=1)
if not d.get('ok'): print('BUILD FAIL', json.dumps(d)[:3000]); sys.exit(1)
for t in range(40):
    v = call('studio', 'get_version', {'id': name, 'include': ['cubin'], 'max_bytes': 4194304})
    c = v.get('cubin_b64')
    if isinstance(c, str): break
    time.sleep(10)
raw = base64.b64decode(c); open(name + '.cubin', 'wb').write(raw)
print('ok', name, gt, len(raw), hashlib.sha256(raw).hexdigest(), json.dumps({k: v.get(k) for k in ('arch', 'gpu_type', 'version_id', 'sm_arch') if k in v}))
