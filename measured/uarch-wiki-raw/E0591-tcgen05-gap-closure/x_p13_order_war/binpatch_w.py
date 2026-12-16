"""binpatch_w.py (UR WAR, item 2): the scheduler gave each unpinned consumer row (UTCHMMA/UTCCP/UTCBAR/LDTM/STTM) its own stall, so
in tc5x_p13_order_war_2 the consumer->writer distance never went below the scheduler's stall (t1-t0 flat for d <= 14). Here, in every
'd' leaf (consumer, pinned NOPs of d-1 cy, pinned writer with an empty wait mask), the consumer's stall field is set to 1 (yield bit as
binpatch_rl.py), so the distance is exactly d. Wait masks / barriers are untouched. Writes w_edit.cubin + w_edits.json."""
import sys, json, base64, re
SP = '<scratch>'
sys.path.insert(0, SP + '/mcp')
from kbrun import call, get_patched_cubin
from cubin import Cubin, w128, split128
ART = 'tc5x_p13_order_war_2'
P = json.load(open(ART + '.patches.json'))['all']
cub_b64, sha = get_patched_cubin(ART, 'w_mma_d', P['patch_id'], P['sha'])
data = base64.b64decode(cub_b64); c = Cubin(data)
CONS = {'w_mma_d': 'UTCHMMA', 'w_mma_idesc': 'UTCHMMA', 'w_mma_adesc': 'UTCHMMA', 'w_mma_bdesc': 'UTCHMMA', 'w_cp_d': 'UTCCP',
        'w_cp_desc': 'UTCCP', 'w_bar': 'UTCBAR', 'w_ldtm': 'LDTM', 'w_sttm': 'STTM', 'w_sttm_data': 'STTM'}
def ctl(v): return dict(stall=(v >> 105) & 15, yld=(v >> 109) & 1, wbar=(v >> 110) & 7, rbar=(v >> 113) & 7, wait=(v >> 116) & 63)
out = {}
for fn, op in CONS.items():
    an = call('kbox', 'sass_analyze', {'cubin_b64': cub_b64, 'kernel': fn, 'max_rows': 16384})
    rows = an['rows']; ws = c.words(fn); edits = []
    for i, r in enumerate(rows):
        t = r['disasm'].strip()
        if not t.startswith(op): continue
        j = i + 1; nops = 0; padcy = 0
        while j < len(rows) and rows[j]['disasm'].strip().startswith('NOP'):
            padcy += ctl(w128(*ws[j]))['stall']; nops += 1; j += 1
        wt = rows[j]['disasm'].strip()
        isw = re.match(r'(UMOV UR\d+, UR\d+|MOV R\d+, R\d+|IMAD\.MOV\.U32 R\d+, RZ, RZ, R\d+|IMAD\.MOV R\d+, RZ, RZ, R\d+)\s*;?$', wt) is not None
        wc = ctl(w128(*ws[j]))
        # leaf id after the block
        lid = None
        for k in range(j, min(j + 60, len(rows))):
            m = re.match(r'(?:MOV|IMAD\.MOV\.U32) R\d+, (?:RZ, RZ, )?(0x[0-9a-f]+|\d+)\s*;?$', rows[k]['disasm'].strip())
            if m: lid = int(m.group(1), 0); break
        v = w128(*ws[i]); before = ctl(v)
        rec = dict(row=i, consumer=t, writer=wt, writer_ctl=wc, nops=nops, pad_cy=padcy, leafid=lid, before=before)
        if isw and lid is not None and 1 <= lid <= 15 and wc['stall'] == 1:
            nv = (v & ~(0xf << 105)) | (1 << 105) | (1 << 109)
            c.set_word(fn, i, *split128(nv)); rec['after'] = ctl(nv); rec['edited'] = True; rec['distance'] = 1 + padcy
            # the exact_safe scheduler overrode the writer's pinned 'B-' with a wait on the consumer's read barrier: clear that bit
            rb = before['rbar']; wv = w128(*ws[j])
            rec['writer_waited_consumer_rbar'] = bool(rb != 7 and (wc['wait'] >> rb) & 1)
            if rec['writer_waited_consumer_rbar']:
                nwv = wv & ~(1 << (116 + rb)); c.set_word(fn, j, *split128(nwv)); rec['writer_after'] = ctl(nwv)
        else:
            rec['edited'] = False
        edits.append(rec)
    out[fn] = edits
    print(fn, 'consumers', len(edits), 'edited', sum(e['edited'] for e in edits),
          'stalls before', sorted(set(e['before']['stall'] for e in edits if e['edited'])), 'distances', sorted(e.get('distance', -1) for e in edits if e['edited']), 'writer waits cleared', sum(e.get('writer_waited_consumer_rbar', False) for e in edits))
open('w_edit.cubin', 'wb').write(bytes(c.data))
json.dump(dict(base_sha=sha, edits=out), open('w_edits.json', 'w'), indent=1)
