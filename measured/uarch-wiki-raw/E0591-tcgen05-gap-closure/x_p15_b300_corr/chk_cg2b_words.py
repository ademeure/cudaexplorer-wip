"""chk_cg2b_words.py: disassemble the 4 cg2b kernels of tc5x_p15_b300_corr_1 and list the distinct UTC* rows + their 128-bit words
(compare with the x_b300 cg2_103 build tc5x_b300_11 words where available)."""
import sys, json, base64, collections
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, '.')
from k103 import disasm
from cubin import Cubin, w128
b = open('tc5x_p15_b300_corr_1_patched.cubin', 'rb').read(); cub = base64.b64encode(b).decode(); c = Cubin(b)
out = {}
for k in ('cg2b_o4_ss', 'cg2b_o4_ts', 'cg2b_o2_ss', 'cg2b_o2_ts'):
    rows = disasm(cub, k); ws = c.words(k)
    cnt = collections.Counter()
    for r in rows:
        if r['disasm'].startswith('UTC') or 'UTC' in r['disasm']:
            v = w128(*ws[r['idx']])
            key = (r['disasm'].split(';')[0].strip(), '%032x' % (v & ((1 << 105) - 1)))
            cnt[key] += 1
    out[k] = [dict(dis=a, word105=w, n=n) for (a, w), n in cnt.items()]
    for (a, w), n in cnt.items(): print(k, n, w, a)
json.dump(out, open('cg2b_words.json', 'w'), indent=1)
