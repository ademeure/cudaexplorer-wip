#!/usr/bin/env python3
"""combo.py <cubin> <kernel> <row> <bit,bit,...> [--base HEX] [--json out]: all 2^k settings of the listed bits."""
import sys, os, json, argparse, itertools
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cubin import Cubin, w128
from bitflip import disasm_words
ap = argparse.ArgumentParser()
ap.add_argument('cubin'); ap.add_argument('kernel'); ap.add_argument('row', type=int); ap.add_argument('bits')
ap.add_argument('--base', default=None); ap.add_argument('--json', default=None); ap.add_argument('--chunk', type=int, default=16)
a = ap.parse_args()
data = open(a.cubin, 'rb').read()
base = int(a.base, 16) if a.base else w128(*Cubin(data).words(a.kernel)[a.row])
bits = [int(x) for x in a.bits.split(',')]
mask = sum(1 << b for b in bits)
vals = []
for combo in range(1 << len(bits)):
    w = base & ~mask
    for i, b in enumerate(bits):
        if combo >> i & 1: w |= 1 << b
    vals.append((combo, w))
chunks = [vals[i:i + a.chunk] for i in range(0, len(vals), a.chunk)]
with ThreadPoolExecutor(8) as ex:
    outs = list(ex.map(lambda ch: disasm_words(data, a.kernel, [w for _, w in ch]), chunks))
res = []
print('bits (LSB first):', bits)
for ch, out in zip(chunks, outs):
    for (combo, w), (t, ctl) in zip(ch, out):
        s = ''.join(str(combo >> i & 1) for i in range(len(bits)))
        res.append(dict(combo=s, word=f"{w:032x}", text=t))
        print(f"{s} {t}")
if a.json: json.dump(dict(base=f"{base:032x}", bits=bits, combos=res), open(a.json, 'w'), indent=1)
