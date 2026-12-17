"""dis_p13.py: sass_analyze every function of the patched cubins (no admin) and extract each leaf's timed window
(rows between the CS2R that writes t0 and the CS2R after it, plus the next 2 rows), keyed by the leaf id MOV that follows the block.
Saves dis_p13.json {func: [{leafid, rows: [[disasm, control], ...]}]}."""
import sys, json, re
SP = '<scratch>'
sys.path.insert(0, SP + '/mcp'); sys.path.insert(0, '.')
from kbrun import call, get_patched_cubin
import run_p13 as RP
out = {}
ARTS = sys.argv[1].split(',') if len(sys.argv) > 1 else [RP.A1, RP.A2]
for art in ARTS:
    P = json.load(open(art + '.patches.json'))['all']
    fns = [k for k, v in RP.KT.items() if v['art'] == art]
    cub, sha = get_patched_cubin(art, fns[0], P['patch_id'], P['sha'])
    for fn in fns:
        an = call('kbox', 'sass_analyze', {'cubin_b64': cub, 'kernel': fn, 'max_rows': 16384})
        if 'rows' not in an: print(fn, 'sass_analyze error', json.dumps(an)[:300]); out[fn] = dict(error=json.dumps(an)[:500]); continue
        rows = an['rows']; leaves = []
        # the block for leaf L sits between 'MOV Rx, L' (leafpre) and the next 'MOV Ry, L' (leafid)
        movs = []
        for k, r in enumerate(rows):
            m = re.match(r'(?:MOV|IMAD\.MOV\.U32) R\d+, (?:RZ, RZ, )?(0x[0-9a-f]+|\d+)\s*;?$', r['disasm'].strip())
            if m and 1 <= int(m.group(1), 0) <= 40: movs.append((k, int(m.group(1), 0)))
        seen = {}
        for k, L in movs:
            if L in seen and seen[L] is not None:
                i = seen[L]; seen[L] = None
                win = [[rows[q]['disasm'], rows[q].get('control')] for q in range(i, k + 1)]
                leaves.append(dict(leafid=L, start=i, end=k, rows=win))
            elif L not in seen: seen[L] = k
        out[fn] = dict(art=art, sha=sha, n_rows=len(rows), windows=leaves)
        print(fn, len(rows), 'windows', len(leaves))
json.dump(out, open('dis_p13_%s.json' % ('_'.join(a[-1] for a in ARTS)), 'w'), indent=1)
