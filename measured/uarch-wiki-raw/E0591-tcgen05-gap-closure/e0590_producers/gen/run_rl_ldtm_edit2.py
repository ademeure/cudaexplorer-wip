# RECOVERED VERBATIM (heredoc #1 of 2) from the Claude Code session transcript
#   file: <session transcript>
#   line: 851  timestamp: 2026-10-11T12:54:13.310Z  tool_use_id: <redacted>
#   it was run as `python3 - <<EOF` with cwd = $SP/tc5/gen and wrote gen/rl_ldtm.json (E0590).
#   Nothing below this header was edited.
import sys, json, base64; sys.path.insert(0, '../../mcp'); sys.path.insert(0, '.')
from kbrun import *; from cfglib import *
cub = base64.b64encode(open('rl_ldtm_edit2.cubin', 'rb').read()).decode()
SENT = 0x7fc0dead
prm = [0x3f803f80, 8 << 16, 16 | (1 << 14), idesc_dense(128, 16), SENT, 0x5a5a0001, 0] + [0] * 9
prmw = prm * 32
items, keys = [], []
for p in range(3):
    for d in range(1, 16):
        it = simple_item(cub, 'rl_ldtm', [p * 15 + d - 1], 256, [], timeout=2.0)
        it['outputs'].append({'spec': 'uint32;n=%d' % len(prmw), 'seed': seed_u32(prmw), 'role': 'input', 'return': {'mode': 'none'}})
        it['plan']['steps'][0]['params'].append({'ptr': 'output', 'idx': 1})
        items.append(it); keys.append((p, d))
r = run_batch(items, label='rl-ldtm')
if 'results' not in r: print(json.dumps(r)[:2000]); sys.exit()
out = {}
for (p, d), res in zip(keys, r['results']):
    st, w = out_words(res)
    v = w[200] if w else None
    out[(p, d)] = 'NEW' if v == (0xc0de0000 | 384) else ('OLD' if v == (0xc0de0000 | 256) else (hex(v) if v is not None else st[:20]))
for p, name in enumerate(['r2ur', 'umov', 'uiadd3']):
    print(name, ' '.join(f'{d}:{out[(p, d)]}' for d in range(1, 16)))
json.dump({f'{p},{d}': v for (p, d), v in out.items()}, open('rl_ldtm.json', 'w'))
