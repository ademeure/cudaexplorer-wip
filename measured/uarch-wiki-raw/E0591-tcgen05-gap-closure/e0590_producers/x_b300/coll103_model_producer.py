# RECOVERED VERBATIM (heredoc #0 of 1) from the Claude Code session transcript
#   file: <session transcript>
#   line: 474  timestamp: 2026-10-12T14:23:54.906Z  tool_use_id: <redacted>
#   it was run as `python3 - <<EOF` with cwd = $SP/tc5/x_b300 and wrote x_b300/coll103_model.json and x_b300/coll103_table.md (E0590).
#   Nothing below this header was edited.
import json
d = json.load(open('res_mm2_coll103.json'))
L = ['| kind | mod | K | N=32 | N=64 | N=128 | N=256 | per-MMA D (all N) |', '|---|---|---|---|---|---|---|---|']
for kind in ('nvf4', 'mxf4'):
    for mod in ('plain', 'akeep'):
        for k96 in (False, True):
            cs = [o for o in d if o.get('kind') == kind and o['mod'] == mod and o['k96'] == k96]
            cy = {o['N']: o['cy_per_mma_SM'] for o in cs}
            per = sorted({o['v0_f32'] / 1441 for o in cs})
            L.append(f"| {kind} | {mod} | {96 if k96 else 64} | " + ' | '.join(f"{cy[N]:g}" for N in (32, 64, 128, 256)) + f" | {per} |")
cs = [o for o in d if o.get('kind') == 'bf16']
L.append('| bf16 | akeep | 16 | N=16: ' + str(cs[0]['cy_per_mma_SM']) + ' | ' + str(cs[1]['cy_per_mma_SM']) + ' | ' + str(cs[2]['cy_per_mma_SM']) + ' | — | ' + str(sorted({o['v0_f32'] / 1441 for o in cs})) + ' |')
# model check
hits, miss = 0, []
for o in d:
    if o.get('kind') not in ('nvf4', 'mxf4'): continue
    K = 96 if o['k96'] else 64; N = o['N']
    F = {('plain', 96, 'nvf4'): 59, ('plain', 96, 'mxf4'): 55, ('plain', 64, 'nvf4'): 39, ('plain', 64, 'mxf4'): 39}.get((o['mod'], K, o['kind']), 0)
    smem = (128 * K / 2 if o['mod'] == 'plain' else 0) + N * K / 2
    pred = max(F, smem / 128, N / 2)
    if abs(pred - o['cy_per_mma_SM']) < 0.01: hits += 1
    else: miss.append((o['kind'], o['mod'], K, N, o['cy_per_mma_SM'], pred))
print('\n'.join(L)); print('model hits', hits, 'misses', miss)
open('coll103_table.md', 'w').write('\n'.join(L) + '\n')
json.dump(dict(hits=hits, misses=miss), open('coll103_model.json', 'w'))
