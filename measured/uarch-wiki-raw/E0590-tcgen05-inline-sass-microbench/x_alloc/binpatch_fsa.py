"""binpatch_fsa.py: take the patched a2_tp cubin of tc5x_alloc_17 (variants 6/7 = 16 x UTCATOMSWS.FIND_AND_SET.ALIGN UPT, URd, URn per
loop iteration), clear the wait mask (bits 116..121) of every FSA in each 16-run except the first (write barriers kept, so the MOV after
the loop still waits for all of them), save tc5x_alloc_17_nowait.cubin, verify by sass_analyze, run variants 6/7 (+ variant 1 control)
on 148 SMs. Writes binpatch_fsa_edits.json, raw_al2_tp_nowait.json, res_al2_tp_nowait.json."""
import sys, json, base64, hashlib, statistics as st
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, '.')
from kbrun import call, get_patched_cubin, item, run_batch, fetch, u32s
from cubin import Cubin, w128, split128
art, fn = 'tc5x_alloc_17', 'a2_tp'
P = json.load(open(art + '.patches.json'))['all']
cub, sha = get_patched_cubin(art, fn, P['patch_id'], P['sha'])
data = base64.b64decode(cub)
rows = call('kbox', 'sass_analyze', {'cubin_b64': cub, 'kernel': fn, 'max_rows': 8192})['rows']
c = Cubin(data); ws = c.words(fn)
edits = []
i = 0
while i < len(rows):
    if 'FIND_AND_SET.ALIGN UPT' in rows[i]['disasm']:
        j = i
        while j < len(rows) and 'FIND_AND_SET.ALIGN UPT' in rows[j]['disasm']: j += 1
        for k in range(i + 1, j):
            v = w128(*ws[k]); old = (v >> 116) & 0x3f
            v &= ~(0x3f << 116)
            c.set_word(fn, k, *split128(v))
            edits.append((k, rows[k]['control'], old))
        i = j
    else:
        i += 1
new = bytes(c.data); nsha = hashlib.sha256(new).hexdigest()
open(art + '_nowait.cubin', 'wb').write(new)
nb64 = base64.b64encode(new).decode()
rows2 = call('kbox', 'sass_analyze', {'cubin_b64': nb64, 'kernel': fn, 'max_rows': 8192})['rows']
check = [(k, rows2[k]['control'], rows2[k]['disasm']) for k, _, _ in edits]
json.dump(dict(base_sha=sha, edited_sha=nsha, edits=edits, after=check), open('binpatch_fsa_edits.json', 'w'), indent=1)
print('edited', len(edits), 'rows; sha', nsha); [print(x) for x in check[:6]]
M32 = 0xffffffff
def mask(n): return ((1 << n) - 1) & M32
cl = [('fail_n1', 1, 1), ('fail_upt_n1_nowait', 6, 1), ('fail_upt_n16_nowait', 6, 16), ('succ_upt_n1_nowait', 7, 1)]
rws = []
for nm, v, n in cl:
    r = [0] * 16; r[0] = v; r[1] = n; r[2] = mask(n); r[13] = 1 | (2 << 8) | (4 << 16) | (8 << 24); r[14] = 0xffff; r[15] = 0; rws.append(r)
raw = run_batch([item(nb64, fn, [w for r in rws for w in r], len(rws), [0, 0, 0], grid=148, block=32, smem=122880, timeout=10.0)], label='fsanowait')
raw['_cubin_sha'] = nsha
json.dump(raw, open('raw_al2_tp_nowait.json', 'w'))
r0 = raw['results'][0]
if not r0.get('outputs'): print('ERR', str(r0.get('error'))[:400]); sys.exit(1)
W = u32s(fetch(r0['outputs'][1])); nc = len(rws); out = dict(edited_sha=nsha, base_sha=sha, cells={})
def lsq(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs); return b, my - b * mx
for ci, (nm, v, n) in enumerate(cl):
    recs = [W[64 * (b * nc + ci): 64 * (b * nc + ci) + 64] for b in range(148)]
    xs = [16, 32, 64, 128]
    sl = [lsq(xs, [st.median([x[2 * (3 * p + r) + 1] for r in range(3)]) for p in range(4)])[0] for x in recs]
    sli = [lsq(xs, [st.median([x[2 * (3 * p + r)] for r in range(3)]) for p in range(4)])[0] for x in recs]
    rung = [st.median(st.median([x[2 * (3 * p + r) + 1] for r in range(3)]) for x in recs) for p in range(4)]
    out['cells'][nm] = dict(cy_per_op_done=st.median(sl), min=min(sl), max=max(sl), cy_per_op_issue=st.median(sli), rung_done_med=rung, ops_per_rung=xs,
                            last=sorted(set(hex(x[30]) for x in recs))[:3])
    print(nm, json.dumps(out['cells'][nm]))
json.dump(out, open('res_al2_tp_nowait.json', 'w'), indent=1)
