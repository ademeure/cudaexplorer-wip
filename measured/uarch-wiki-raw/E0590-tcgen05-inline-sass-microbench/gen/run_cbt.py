import sys, json; sys.path.insert(0, '../../mcp'); sys.path.insert(0, '.')
from kbrun import *
P = json.load(open('tc5_cbt.patches.json'))
cub, sha = get_patched_cubin('tc5_cbt', 'cbt', P['cbt']['patch_id'], P['cbt']['sha'])
modes = [int(x) for x in sys.argv[1].split(',')]
ONE = int(sys.argv[2], 0) if len(sys.argv) > 2 else 1   # second-phase parity word: 1 (old, bit 0) or 0x80000000 (bit 31, correct)
items = [simple_item(cub, 'cbt', [m], 4, [0x3f803f80, 8 << 16, 16 | (1 << 14), 0x08100490, 0, ONE], timeout=2.0) for m in modes]
r = run_batch(items, label='cbt')
json.dump(r, open('cbt_result_%s%s.json' % (sys.argv[1].replace(',', '_'), '_p31' if ONE == 0x80000000 else ''), 'w'))
for m, res in zip(modes, r['results']):
    print(m, out_words(res))
