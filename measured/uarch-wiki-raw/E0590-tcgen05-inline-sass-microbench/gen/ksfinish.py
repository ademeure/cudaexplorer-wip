"""ksfinish.py <name> <func> : record the active inline-sass patch of <name> (after a build whose reply was lost) in <name>.patches.json."""
import sys, json; sys.path.insert(0, '../../mcp')
from kbrun import call, get_patched_cubin
name, func = sys.argv[1], sys.argv[2]
p = call('studio', 'patches', {'name': name})
pid = p['active_patch']
cub, sha = get_patched_cubin(name, func, pid)
json.dump({'all': dict(patch_id=pid, sha=sha)}, open(name + '.patches.json', 'w'))
print(name, pid, sha)
