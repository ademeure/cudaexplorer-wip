"""shpatch2.py: turn the placeholder 'UTCCP.T.S.4dp256bit tmem[URa], gdesc[URb]' rows of every o4_* kernel (tc5x_utccp_6 patched
cubin) into 'UTCSHIFT.DOWN tmem[URa]': opcode bit 0 -> 0, bit 80 -> 1 (DOWN), desc-UR field [32:40) -> 0, shape bits 83/84/88 -> 0.
Control bits are kept. Writes o4_patched.cubin + shpatch2.json (every edited row before/after + re-disassembly)."""
import sys, json, base64, re
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, '.')
from kbrun import call, get_patched_cubin
from cubin import Cubin, w128, split128
from gen_x4 import VARS, kname
ART = 'tc5x_utccp_6'
P = json.load(open(ART + '.patches.json'))['all']
b64, sha = get_patched_cubin(ART, kname('m'), P['patch_id'], P['sha'])
c = Cubin(base64.b64decode(b64))
log = dict(base_sha=sha, edits=[])
names = [kname(v) for v in VARS]
for k in names:
    an = call('kbox', 'sass_analyze', {'cubin_b64': b64, 'kernel': k, 'max_rows': 4096})
    ws = c.words(k)
    for r in an['rows']:
        t = r['disasm'].strip()
        if re.match(r'UTCCP\.T\.S\.4dp256bit tmem\[UR\d+\], gdesc\[UR\d+\]$', t):
            v = w128(*ws[r['idx']])
            nv = ((v & ~1) | (1 << 80)) & ~(0xff << 32) & ~((1 << 83) | (1 << 84) | (1 << 88))
            c.set_word(k, r['idx'], *split128(nv))
            log['edits'].append(dict(kernel=k, idx=r['idx'], before=t, before_word='%032x' % v, after_word='%032x' % nv, control=r.get('control')))
nb64 = base64.b64encode(bytes(c.data)).decode()
for k in names:
    an = call('kbox', 'sass_analyze', {'cubin_b64': nb64, 'kernel': k, 'max_rows': 4096})
    rows = {r['idx']: r for r in an['rows']}
    for e in log['edits']:
        if e['kernel'] == k:
            e['after'] = rows[e['idx']]['disasm']; e['after_control'] = rows[e['idx']].get('control')
            e['next_row'] = rows.get(e['idx'] + 1, {}).get('disasm'); e['prev_row'] = rows.get(e['idx'] - 1, {}).get('disasm')
open('o4_patched.cubin', 'wb').write(bytes(c.data))
json.dump(log, open('shpatch2.json', 'w'), indent=1)
for e in log['edits']: print(e['kernel'], e['idx'], e['before'], '->', e['after'], e['control'], e['after_control'], '| prev:', e['prev_row'], '| next:', e['next_row'])
