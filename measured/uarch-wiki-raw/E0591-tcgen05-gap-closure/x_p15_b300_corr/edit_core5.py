"""edit_core5.py (CORE 5): binary edits of the tc5x_b300_2 timing cubin (sha 3432af58..., x_b300/tc5x_b300_2_patched.cubin).
 E1 'imma'   : every UTCHMMA word of mma_h_ss gets bit 72 set (kind [72:74) 00 -> 01 = UTCIMMA on sm_100a).
 E2 'h_b11'  : every UTCHMMA word of mma_h_ss gets bit 11 set (form 2 -> 6; sm_103a decoder: UTCQMMA ..., tmem[URZ]).
 E3 'o4_b11' : every UTCOMMA.BLOCK16 word of mma_o4_ss gets bit 11 set (sm_103a decoder: UTCQMMA ..., tmem[URx], b63=1).
Each edited cubin is re-disassembled (KernelBox sass_analyze, sm_103a decoder) and the decode of every edited row is saved."""
import sys, json, base64, hashlib
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, '.')
from cubin import Cubin, w128, split128
from k103 import disasm
src = open('tc5x_b300_2_patched.cubin', 'rb').read()
assert hashlib.sha256(src).hexdigest() == json.load(open('tc5x_b300_2.patches.json'))['all']['sha']
cub0 = base64.b64encode(src).decode()
EDITS = {'imma': ('mma_h_ss', 'UTCHMMA', 1 << 72), 'h_b11': ('mma_h_ss', 'UTCHMMA', 1 << 11), 'o4_b11': ('mma_o4_ss', 'UTCOMMA.BLOCK16', 1 << 11)}
rows0 = {k: disasm(cub0, k) for k in ('mma_h_ss', 'mma_o4_ss')}
out = {}
for name, (kern, op, bit) in EDITS.items():
    c = Cubin(src); ws = c.words(kern); ed = []
    for r in rows0[kern]:
        if r['disasm'].split(' ')[0] == op:
            v = w128(*ws[r['idx']]); assert not (v & bit), (name, r)
            c.set_word(kern, r['idx'], *split128(v | bit)); ed.append((r['idx'], '%032x' % v, '%032x' % (v | bit), r['disasm']))
    b = bytes(c.data); cub = base64.b64encode(b).decode()
    rows = disasm(cub, kern)
    dec = sorted({rows[i]['disasm'] if isinstance(rows, list) and i < len(rows) else str(rows)[:200] for i, *_ in ed})
    open(f'edit_{name}.cubin', 'wb').write(b)
    out[name] = dict(kernel=kern, op=op, bit=bit.bit_length() - 1, n_edits=len(ed), sha=hashlib.sha256(b).hexdigest(),
                     decoded_after=dec, edits=ed)
    print(name, kern, 'edits', len(ed), 'sha', out[name]['sha'][:12], 'decoded as:', dec[:4])
json.dump(dict(src_sha=hashlib.sha256(src).hexdigest(), edits=out), open('core5_edits.json', 'w'), indent=1)
