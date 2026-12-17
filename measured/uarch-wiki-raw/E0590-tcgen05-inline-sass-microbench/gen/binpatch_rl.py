import sys, json, base64, re; sys.path.insert(0, '../../mcp'); sys.path.insert(0, '.')
from kbrun import *
from cubin import Cubin, w128, split128
P = json.load(open('tc5_rl3.patches.json'))['all']
cub_b64, sha = get_patched_cubin('tc5_rl3', 'rl_ldtm', P['patch_id'], P['sha'])
data = base64.b64decode(cub_b64)
open('rl_ldtm_base.cubin', 'wb').write(data)
import subprocess
an = call('kbox', 'sass_analyze', {'cubin_b64': cub_b64, 'kernel': 'rl_ldtm', 'max_rows': 4096})
rows = an['rows']
c = Cubin(data)
ws = c.words('rl_ldtm')
edits = []
for i, r in enumerate(rows):
    m = re.match(r'UMOV UR(\d+), 0x77([0-9a-f]{2})$', r['disasm'].strip())
    if not m: continue
    tag = int(m.group(2), 16); p, d = tag >> 6, tag & 0x3f
    # next producer row writing UV0 followed by LDTM
    for j in range(i + 1, i + 8):
        t = rows[j]['disasm']
        if t.startswith('LDTM'):
            prod = j - 1
            lo, hi = ws[prod]
            v = w128(lo, hi)
            v = (v & ~(0xf << 105)) | ((d & 0xf) << 105)
            if d < 12: v |= (1 << 109)  # keep the yield/word convention the assembler used for short stalls
            c.set_word('rl_ldtm', prod, *split128(v))
            ldv = w128(*ws[j]); wait = (ldv >> 116) & 0x3f
            edits.append((p, d, prod, rows[prod]['disasm'], rows[prod]['control'], t, wait))
            break
open('rl_ldtm_edit.cubin', 'wb').write(bytes(c.data))
an2 = call('kbox', 'sass_analyze', {'cubin_b64': base64.b64encode(bytes(c.data)).decode(), 'kernel': 'rl_ldtm', 'max_rows': 4096})
rows2 = an2['rows']
for p, d, prod, txt, ctl, t, wait in edits:
    print(p, d, prod, txt, ctl, '->', rows2[prod]['control'], '| next:', rows2[prod + 1]['control'], t, 'wait', wait)
json.dump(dict(edits=edits), open('rl_ldtm_edits.json', 'w'))
