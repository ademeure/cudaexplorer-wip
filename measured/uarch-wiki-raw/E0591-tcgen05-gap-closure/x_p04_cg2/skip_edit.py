"""skip_edit.py: device-side negative control for the x_cg2b gate. In cg2b_h_ss of the patched tc5x_cg2b_1 cubin, predicate OFF
(guard @!PT: bit 15 set on a @PT word) exactly ONE MMA: the first of the 32 stamped UTCHMMA.2CTA of the stamps section. The kernel's
nmma count is unchanged, so every live D cell must read (nmma-1)*expect != nmma*expect. Writes cub/tc5x_cg2b_1_skip1.cubin, skip_edit_report.json."""
import sys, json, base64, os
D = '<scratch>/tc5/x_p04_cg2'
sys.path.insert(0, '<scratch>/mcp')
from kbrun import call
from cubin import Cubin, w128, split128
data = base64.b64decode(open(f'{D}/cub/tc5x_cg2b_1.b64').read())
c = Cubin(data); k = 'cg2b_h_ss'
def dis(blob):
    d = call('kbox', 'sass_analyze', {'cubin_b64': base64.b64encode(blob).decode(), 'max_rows': 16384, 'kernel': k})
    return {r['idx']: r['disasm'] for r in d['rows']}
before = dis(bytes(c.data))
idx = sorted(before)
mma = [i for i in idx if 'UTCHMMA' in (before[i] or '')]
# stamped MMAs: UTCHMMA whose next instruction is a CS2R ... SR_CLOCKLO
st = [i for i in mma if 'CS2R' in (before.get(i + 1) or '') and 'SR_CLOCKLO' in (before.get(i + 1) or '')]
runs = []
for i in st:
    if runs and i - runs[-1][-1] == 2: runs[-1].append(i)
    else: runs.append([i])
print('n UTCHMMA', len(mma), 'stamped', len(st), 'runs', [len(r) for r in runs])
runs = [r for r in runs if len(r) == 32]; assert len(runs) == 1, runs
tgt = runs[0][0]
lo, hi = c.words(k)[tgt]; v = w128(lo, hi)
assert ((v >> 12) & 0xf) == 0x7, hex((v >> 12) & 0xf)   # @PT
v2 = v | (1 << 15)
c.set_word(k, tgt, *split128(v2))
after = dis(bytes(c.data))
diff = [i for i in idx if before.get(i) != after.get(i)]
rep = dict(kernel=k, target_idx=tgt, before=before[tgt], after=after[tgt], ctx_before=[before.get(tgt + j) for j in (-2, -1, 1, 2)],
           changed_rows=diff, word_before=hex(v), word_after=hex(v2), n_stamped=len(st))
open(f'{D}/cub/tc5x_cg2b_1_skip1.cubin', 'wb').write(bytes(c.data))
open(f'{D}/cub/tc5x_cg2b_1_skip1.b64', 'w').write(base64.b64encode(bytes(c.data)).decode())
import hashlib; rep['sha_after'] = hashlib.sha256(bytes(c.data)).hexdigest()
json.dump(rep, open(f'{D}/skip_edit_report.json', 'w'), indent=1)
print(json.dumps(rep, indent=1))
