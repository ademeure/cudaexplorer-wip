#!/usr/bin/env python3
"""Exercise both branches and every input lane of conditional-store readers."""
import argparse
import json
import struct
from pathlib import Path
from install_sides import post, check_audit
from install_rare import NAMES


def bits(x):
    return struct.unpack('<I', struct.pack('<f', x))[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base', default='http://127.0.0.1:8321')
    ap.add_argument('--arch', default='sm_103a')
    ap.add_argument('--evidence', type=Path, required=True)
    args = ap.parse_args()
    args.evidence.mkdir(parents=True, exist_ok=True)
    probe = post(args.base, 'sassrun', dict(name='dram_read_dual_all',
                 function='dram_read_dual_all', bench=False))
    physical_sms = check_audit(probe, balanced=False)['physical_sms']
    for function in NAMES:
        name = function + '_check'
        persistent = function != 'dram_read_dual_rare'
        blocks = (physical_sms if '_all_' in function else 70 if 'local70' in function
                  else 140 if 'dual70' in function else 3)
        stride = blocks*128
        post(args.base, 'recompile', dict(name=name, arch=args.arch, need_ptx=False,
             source=Path(__file__).with_name(function+'.cu').read_text()))
        # Zero-length positive control; a nonzero matching signature; then
        # independently perturb all four lanes of each input at magic=0.
        cases = [(0, 0, None), (4, 0x3f80000000000000, (0, 0))]
        cases += [(4, 0, (side, lane)) for side in (0, 1) for lane in range(4)]
        for case, (n, magic, changed) in enumerate(cases):
            inputs = [[0.0]*4, [0.0]*4]
            if changed:
                inputs[changed[0]][changed[1]] = 1.0
            expected = ([0 if magic == 0 else -99]*(2*stride)) + [-99]*8
            if n:
                for side, x in enumerate(inputs):
                    sig = (bits(x[0]+x[1]) << 32) | bits(x[2]+x[3])
                    expected[side*stride] = sum(x) if sig == magic else -99
            plan = ('grid = "num_sms"\nsmem = 131072\ncooperative = true\n'
                    if persistent else 'grid = [3, 1, 1]\n')
            plan += 'block = [128, 1, 1]\nbench = false\natol = 0.0\nrtol = 0.0\n'
            plan += ('readback = { a0 = 0, a1 = 0, out = 16, audit = 256, sm_side = 256 }\n'
                     if persistent else 'readback = { a0 = 0, a1 = 0, out = 16 }\n')
            plan += f'[args]\na0 = {json.dumps(inputs[0])}\na1 = {json.dumps(inputs[1])}\n'
            plan += f'out = {{ fill = "constant", n = {len(expected)}, value = -99.0 }}\nn = {n}\nmagic = {magic}\n'
            if persistent:
                plan += 'sm_side = { fill = "sm_side" }\naudit = "uint32;n=256"\naudit_enabled = 1\n'
            plan += '[places]\na0 = "side0"\na1 = "side1"\n[expected]\nout = '+json.dumps(expected,separators=(',', ':'))+'\n'
            post(args.base, 'plan', dict(name=name, function=function, source=plan, format='toml'))
            r = post(args.base, 'sassrun', dict(name=name, function=function))
            (args.evidence/f'{function}-{case}.json').write_text(json.dumps(r,indent=2))
            assert r.get('expected_verdict', {}).get('pass') is True, r.get('expected_verdict')
            if persistent:
                check_audit(r, balanced='_all_' not in function)
            print(function, case, 'PASS', flush=True)


if __name__ == '__main__':
    main()
