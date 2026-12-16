"""ws_edit.py: control for the .WS.2CTA trap. Fetch the patched tc5x_cg2b_2 cubin, clear bit 83 (.WS) in every UTCHMMA word of
cg2b_hws_ss and cg2b_hws_ts (-> plain UTCHMMA.2CTA), re-disassemble to verify, write cub/tc5x_cg2b_2_noWS.cubin and ws_edit_report.json."""
import sys, json, base64, os, re
sys.path.insert(0, '<scratch>/mcp')
X = '<scratch>/tc5/x_cg2b'
from kbrun import call, get_patched_cubin
from cubin import Cubin, w128, split128
os.makedirs(f'{X}/cub', exist_ok=True)
P = json.load(open(f'{X}/tc5x_cg2b_2.patches.json'))['all']
cb64, sha = get_patched_cubin('tc5x_cg2b_2', 'cg2b_hws_ss', P['patch_id'], P['sha'])
data = base64.b64decode(cb64)
open(f'{X}/cub/tc5x_cg2b_2.cubin', 'wb').write(data)
c = Cubin(data)
rep = dict(sha=sha, edits=[])
def dis(blob, k):
    d = call('kbox', 'sass_analyze', {'cubin_b64': base64.b64encode(blob).decode(), 'max_rows': 8192, 'kernel': k})
    return {r['idx']: r['disasm'] for r in d['rows']}
for k in ('cg2b_hws_ss', 'cg2b_hws_ts'):
    before = dis(bytes(c.data), k)
    W = c.words(k)
    n = 0
    for i, (lo, hi) in enumerate(W):
        v = w128(lo, hi)
        if (v & 0x1ff) == 0x1ea and (v >> 83) & 1:
            v &= ~(1 << 83); c.set_word(k, i, *split128(v)); n += 1
            rep['edits'].append(dict(kernel=k, idx=i, before=before.get(i)))
    after = dis(bytes(c.data), k)
    for e in rep['edits']:
        if e['kernel'] == k: e['after'] = after.get(e['idx'])
    rep[k + '_n'] = n
open(f'{X}/cub/tc5x_cg2b_2_noWS.cubin', 'wb').write(bytes(c.data))
json.dump(rep, open(f'{X}/ws_edit_report.json', 'w'), indent=1)
print({k: rep[k] for k in rep if k.endswith('_n')})
for e in rep['edits'][:3] + rep['edits'][-2:]: print(e['kernel'], e['idx'], '|', e['before'], '->', e['after'])
print('all after lack .WS:', all('.WS' not in (e['after'] or '.WS') for e in rep['edits']), 'all before had .2CTA.WS:', all('2CTA.WS' in (e['before'] or '') for e in rep['edits']))
