#!/usr/bin/env python3
"""Check complete outputs, vector tails and untouched guards through KernelScope.

Run after install.py. Verification uses separate *_check catalog entries so
benchmark plans stay intact. Exact, small integer data avoids tolerance hiding
an indexing error. Requires the live KernelScope/KernelBox GPU boundary.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from install_demos import post


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base', default='http://127.0.0.1:8321')
    ap.add_argument('--arch', default='sm_103a')
    ap.add_argument('--evidence', type=Path, required=True)
    opts = ap.parse_args()
    opts.evidence.mkdir(parents=True, exist_ok=True)
    for kind in ('read', 'write', 'copy', 'scale', 'triad'):
        function = 'dram_' + kind
        name = function + '_check'
        post(opts.base, 'recompile', dict(name=name, arch=opts.arch,
             source=Path(__file__).with_name(function+'.cu').read_text(), need_ptx=False))
        for n in (0, 1, 3, 4, 2053, 16385):
            threads = 384
            count = max(n, 1)
            a = [float(i % 97) for i in range(count)]
            b = [float(i % 31) for i in range(count)]
            out_count = threads if kind == 'read' else count
            # Eight poison guard elements after the legal destination range.
            expected = [-99.0] * (out_count + 8)
            if kind == 'read':
                for tid in range(threads):
                    acc = [0.0] * 4
                    for i in range(tid, n // 4, threads):
                        for lane in range(4):
                            acc[lane] += a[4*i+lane]
                    j = (n // 4)*4 + tid
                    if j < n:
                        acc[0] += a[j]
                    expected[tid] = sum(acc)
            else:
                for i in range(n):
                    expected[i] = {'write': 1.0, 'copy': a[i],
                                   'scale': 2*a[i], 'triad': 2*a[i]+b[i]}[kind]
            plan = 'grid = [3, 1, 1]\nblock = [128, 1, 1]\nbench = false\natol = 0.0\nrtol = 0.0\n[args]\n'
            if kind != 'write':
                plan += 'a = ' + json.dumps(a) + '\n'
            if kind == 'triad':
                plan += 'b = ' + json.dumps(b) + '\n'
            plan += f'out = {{ fill = "constant", n = {out_count+8}, value = -99.0 }}\nn = {n}\n'
            plan += '[expected]\nout = ' + json.dumps(expected) + '\n'
            post(opts.base, 'plan', dict(name=name, function=function, source=plan, format='toml'))
            result = post(opts.base, 'sassrun', dict(name=name, function=function))
            (opts.evidence / f'{kind}-{n}.json').write_text(json.dumps(result, indent=2))
            assert result.get('expected_verdict', {}).get('pass') is True, result.get('expected_verdict')
            print(f'{kind} n={n}: passed (full expected output + guards)', flush=True)


if __name__ == '__main__':
    main()
