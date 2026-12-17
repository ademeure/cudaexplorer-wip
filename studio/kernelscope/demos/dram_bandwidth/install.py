#!/usr/bin/env python3
"""Install and optionally benchmark the DRAM gallery through KernelScope HTTP."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from install_demos import post

KINDS = ('read', 'write', 'copy', 'scale', 'triad')
POLICIES = ('default', 'side0', 'side1', 'stripe', 'cross')


def plan_for(kind, policy):
    plan = Path(__file__).with_name('dram_' + kind + '.toml').read_text()
    if policy == 'default':
        return plan
    # The read checksum would round up to two 16 MiB stripe chunks: leave it unplaced.
    buffers = (['a'] if kind == 'read' else ['out'] if kind == 'write'
               else ['a', 'b', 'out'] if kind == 'triad' else ['a', 'out'])
    plan += '\n[places]\n'
    for name in buffers:
        place = ('side1' if name == 'out' else 'side0') if policy == 'cross' else policy
        plan += f'{name} = "{place}"\n'
    return plan


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base', default='http://127.0.0.1:8321')
    ap.add_argument('--arch', default='sm_103a')
    ap.add_argument('--policies', nargs='+', choices=POLICIES, default=list(POLICIES))
    ap.add_argument('--bench', action='store_true')
    ap.add_argument('--evidence', type=Path, default=Path('dram-bandwidth-results'))
    opts = ap.parse_args()
    opts.evidence.mkdir(parents=True, exist_ok=True)
    rows = []
    for kind in KINDS:
        function = 'dram_' + kind
        source = Path(__file__).with_name(function+'.cu').read_text()
        for policy in opts.policies:
            if policy == 'cross' and kind in ('read', 'write'):
                continue
            name = function + ('' if policy == 'default' else '_' + policy)
            post(opts.base, 'recompile', dict(name=name, source=source, arch=opts.arch, need_ptx=False))
            post(opts.base, 'plan', dict(name=name, function=function,
                                        source=plan_for(kind, policy), format='toml'))
            print(name + ': installed', flush=True)
            if opts.bench:
                result = post(opts.base, 'sassrun', dict(name=name, function=function))
                (opts.evidence / (name+'.json')).write_text(json.dumps(result, indent=2))
                ms = result['benchmark']['median_ms']
                traffic = (1 << 29) * (3 if kind == 'triad' else 2 if kind in ('copy', 'scale') else 1)
                if kind == 'read':
                    traffic += 4096 * 256 * 4  # one checksum per thread
                row = dict(name=name, median_ms=ms, logical_bytes=traffic,
                           TB_s=traffic/(ms*1e9), execution=result['execution'],
                           cubin_sha256=result['cubin_sha256'], run_id=result['run_id'])
                rows.append(row)
                (opts.evidence / 'summary.json').write_text(json.dumps(rows, indent=2))
                print(f'{name}: {ms:.6f} ms, {row["TB_s"]:.3f} TB/s', flush=True)


if __name__ == '__main__':
    main()
