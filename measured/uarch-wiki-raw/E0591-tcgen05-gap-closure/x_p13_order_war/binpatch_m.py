"""binpatch_m.py (Law M): from the patched tc5x_p13_order_war_2 cubin, function lawm, locate the tool-scheduled leaves u (leafid 9),
u2 (10), u3 (11): rows STTM; FENCE.VIEW.ASYNC.T; LDTM; ... In u2 clear the fence's write-barrier bit from the LDTM wait mask;
in u3 clear the LDTM's whole wait mask. u stays as the control. Writes lawm_edit.cubin + lawm_edits.json (before/after control words)."""
import sys, json, base64, re
SP = '<scratch>'
sys.path.insert(0, SP + '/mcp')
from kbrun import call, get_patched_cubin
from cubin import Cubin, w128, split128
ART = 'tc5x_p13_order_war_2'
P = json.load(open(ART + '.patches.json'))['all']
cub_b64, sha = get_patched_cubin(ART, 'lawm', P['patch_id'], P['sha'])
data = base64.b64decode(cub_b64)
open('lawm_base.cubin', 'wb').write(data)
an = call('kbox', 'sass_analyze', {'cubin_b64': cub_b64, 'kernel': 'lawm', 'max_rows': 8192})
rows = an['rows']
json.dump(rows, open('lawm_base_rows.json', 'w'))
c = Cubin(data); ws = c.words('lawm')
def ctl(v): return dict(stall=(v >> 105) & 15, yld=(v >> 109) & 1, wbar=(v >> 110) & 7, rbar=(v >> 113) & 7, wait=(v >> 116) & 63)
found = {}
for i, r in enumerate(rows):
    if not r['disasm'].strip().startswith('FENCE.VIEW.ASYNC.T'): continue
    # STTM before, LDTM after (within a few rows)
    j = next((j for j in range(i + 1, i + 6) if rows[j]['disasm'].strip().startswith('LDTM')), None)
    if j is None: continue
    # leaf id: first 'MOV Rx, 0x..' / 'IMAD.MOV.U32 Rx, RZ, RZ, 0x..' after the block
    lid = None
    for k in range(j + 1, min(j + 40, len(rows))):
        m = re.match(r'(?:MOV|IMAD\.MOV\.U32) R\d+, (?:RZ, RZ, )?(0x[0-9a-f]+|\d+)\s*;?$', rows[k]['disasm'].strip())
        if m: lid = int(m.group(1), 0); break
    vf = w128(*ws[i]); vl = w128(*ws[j])
    found[lid] = dict(fence_row=i, ldtm_row=j, fence=rows[i]['disasm'], ldtm=rows[j]['disasm'], fence_ctl=ctl(vf), ldtm_ctl=ctl(vl),
                      between=[rows[k]['disasm'] for k in range(i - 2, j + 3)])
print(json.dumps(found, indent=1)[:4000])
edits = []
for lid, mode in ((10, 'u2_clear_fence_bit'), (11, 'u3_clear_all_waits')):
    if lid not in found: print('leaf', lid, 'not found'); continue
    f = found[lid]; j = f['ldtm_row']; v = w128(*ws[j]); wb = f['fence_ctl']['wbar']
    if mode.startswith('u2'):
        if wb == 7: print('fence has no write barrier in leaf', lid); nv = v
        else: nv = v & ~(1 << (116 + wb))
    else:
        nv = v & ~(63 << 116)
    c.set_word('lawm', j, *split128(nv))
    edits.append(dict(leafid=lid, mode=mode, row=j, before=ctl(v), after=ctl(nv)))
open('lawm_edit.cubin', 'wb').write(bytes(c.data))
eb64 = base64.b64encode(bytes(c.data)).decode()
an2 = call('kbox', 'sass_analyze', {'cubin_b64': eb64, 'kernel': 'lawm', 'max_rows': 8192})
for e in edits:
    e['control_text_after'] = an2['rows'][e['row']]['control']; e['control_text_before'] = rows[e['row']]['control']
    e['disasm_after'] = an2['rows'][e['row']]['disasm']
json.dump(dict(found={str(k): v for k, v in found.items()}, edits=edits, base_sha=sha), open('lawm_edits.json', 'w'), indent=1)
print(json.dumps(edits, indent=1))
