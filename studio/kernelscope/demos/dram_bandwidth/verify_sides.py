#!/usr/bin/env python3
"""Full CPU-reference and residency checks for the two-side readers."""
import argparse
import copy
import json
from pathlib import Path
from install_sides import post, check_audit


def plan(kind, n, num_sms=None):
    local = kind != 'dual'
    block = 128 if kind in ('dual', 'dual_all') else 256
    stride = (num_sms if kind == 'dual_all' else 140 if kind == 'dual70' else 70)*block if local else 3*block
    expected = [0]*(2*stride) + [-99]*8
    for side, period in enumerate((97, 101)):
        for i in range((n//4)*4):
            expected[side*stride + (i//4) % stride] += i % period
        for j in range(n % 4):
            expected[side*stride + j] += ((n//4)*4 + j) % period
    header = ('grid = "num_sms"\nsmem = 131072\ncooperative = true\n'
              if local else 'grid = [3, 1, 1]\n')
    header += f'block = [{block}, 1, 1]\nbench = false\natol = 0.0\nrtol = 0.0\n'
    header += ('readback = { a0 = 0, a1 = 0, out = 16, sm_side = 256, audit = 256 }\n'
               if local else 'readback = { a0 = 0, a1 = 0, out = 16 }\n')
    header += f'[args]\na0 = {{ fill = "seq", n = {max(n,1)}, wrap = 97 }}\n'
    header += f'a1 = {{ fill = "seq", n = {max(n,1)}, wrap = 101 }}\n'
    header += f'out = {{ fill = "constant", n = {len(expected)}, value = -99.0 }}\nn = {n}\n'
    if local:
        header += 'sm_side = { fill = "sm_side" }\naudit = "uint32;n=256"\n'
    return (header + '[places]\na0 = "side0"\na1 = "side1"\n[expected]\nout = '
            + json.dumps(expected, separators=(',', ':')) + '\n')



def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base', default='http://127.0.0.1:8321')
    ap.add_argument('--kinds', nargs='+', choices=('dual', 'local70', 'dual70', 'dual_all'), default=['dual', 'local70', 'dual70', 'dual_all'])
    ap.add_argument('--arch', default='sm_103a')
    ap.add_argument('--evidence', type=Path, required=True)
    args = ap.parse_args()
    args.evidence.mkdir(parents=True, exist_ok=True)
    for kind in args.kinds:
        function = 'dram_read_' + kind
        name = function + '_check'
        post(args.base, 'recompile', dict(name=name, arch=args.arch, need_ptx=False,
             source=Path(__file__).with_name(function+'.cu').read_text()))
        num_sms = None
        if kind == 'dual_all':
            discovery = Path(__file__).with_name(function+'.toml').read_text()
            discovery = discovery.replace('n = 134217728', 'n = 1').replace(
                'bench = { benchtime = 0.25, warmup = 5 }', 'bench = false')
            post(args.base, 'plan', dict(name=name, function=function, source=discovery, format='toml'))
            sample = post(args.base, 'sassrun', dict(name=name, function=function))
            num_sms = check_audit(sample, balanced=False)['physical_sms']
        for n in (0, 1, 3, 4, 300001, 1048593):
            post(args.base, 'plan', dict(name=name, function=function,
                 source=plan(kind, n, num_sms), format='toml'))
            result = post(args.base, 'sassrun', dict(name=name, function=function))
            (args.evidence / f'{kind}-{n}.json').write_text(json.dumps(result, indent=2))
            assert result.get('expected_verdict', {}).get('pass') is True, result.get('expected_verdict')
            if kind != 'dual':
                audit = check_audit(result, balanced=kind.endswith('70'))
                # The audit must reject a duplicate-SM schedule, even if
                # its side totals could still look balanced.
                bad = copy.deepcopy(result)
                words = next(o['values'] for o in bad['outputs'] if o['name'] == 'audit')
                words[0] = words[1]
                try:
                    check_audit(bad, balanced=kind.endswith('70'))
                except AssertionError:
                    pass
                else:
                    raise RuntimeError('duplicate-SM audit was accepted')
            else:
                audit = {}
            print(kind, n, 'full output + guards PASS', audit, flush=True)


if __name__ == '__main__':
    main()
