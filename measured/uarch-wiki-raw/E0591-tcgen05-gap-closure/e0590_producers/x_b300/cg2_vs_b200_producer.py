# RECOVERED VERBATIM (heredoc #0 of 1) from the Claude Code session transcript
#   file: <session transcript>
#   line: 565  timestamp: 2026-10-12T14:36:58.373Z  tool_use_id: <redacted>
#   it was run as `python3 - <<EOF` with cwd = $SP/tc5/x_b300 and wrote x_b300/cg2_vs_b200.json and x_b300/cg2_table.md (E0590).
#   Nothing below this header was edited.
import json
SP = '<scratch>'
b2 = {(o['form'], o.get('kind'), o['M'], o['N']): o for o in json.load(open(SP + '/tc5/gen/res_cg2.json'))['summ'] if 'error' not in o}
a = json.load(open('res_cg2_103.json'))['summ'] + json.load(open('res_cg2_103_iso.json'))['summ']
L = ['| form | kind | K | M | N | B300 cy/MMA | B200 cy/MMA (E0580 `gen/res_cg2.json`, K=64 only) | MAC/cy/SM | D per MMA (rank0 col0, colN-1; rank1 …) | rung_done_med (32/64/128/256 MMAs) |', '|---|---|---|---|---|---|---|---|---|---|']
hit = miss = 0; misses = []
for o in sorted(a, key=lambda o: (o['form'], o['kind'], o['K'], o['M'], o['N'])):
    if 'error' in o:
        L.append(f"| {o['form']} | {o['kind']} | {o['K']:g} | {o['M']} | {o['N']} | **{o['error'].split(': ')[-1]}** | | | | |"); continue
    ref = b2.get((o['form'], o['kind'], o['M'], o['N'])) if o['K'] in (16, 64) else None
    if ref is not None:
        if abs(ref['cy'] - o['cy']) < 0.01: hit += 1
        else: miss += 1; misses.append((o['form'], o['kind'], o['M'], o['N'], o['cy'], ref['cy']))
    L.append(f"| {o['form']} | {o['kind']} | {o['K']:g} | {o['M']} | {o['N']} | {o['cy']:g} | {ref['cy'] if ref else '—'} | {o['MAC_per_cy_per_SM']:.0f} | {o['per_mma']} | {o['rung_done_med']} |")
open('cg2_table.md', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L)); print('B300 vs B200 K=64/bf16 cg2 cy:', hit, 'hits', miss, 'misses', misses)
json.dump(dict(hits=hit, misses=misses), open('cg2_vs_b200.json', 'w'))
