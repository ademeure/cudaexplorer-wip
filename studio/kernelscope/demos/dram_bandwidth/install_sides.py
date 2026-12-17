#!/usr/bin/env python3
"""Install four full-coverage, two-side DRAM readers on the local B300."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from install_demos import post


def check_audit(result, balanced=True):
    """Require one block per physical SM; select 70 per side or every SM."""
    outputs = {o['name']: o['values'] for o in result['outputs']}
    mapping = outputs['sm_side']
    sms = {i for i, e in enumerate(mapping) if e != 255}
    records = outputs['audit'][:len(sms)]
    assert len(records) == len(sms)
    ids = [word >> 8 for word in records]
    assert len(set(ids)) == len(ids) and set(ids) == sms, (ids, sms)
    ranks = {0: [], 1: []}
    populations = [0, 0]
    for word in records:
        smid, e = word >> 8, word & 255
        assert e == mapping[smid] and e != 255
        side, rank = e >> 7, e & 127
        populations[side] += 1
        if not balanced or rank < 70:
            ranks[side].append(rank)
    for side in (0, 1):
        assert sorted(ranks[side]) == list(range(70 if balanced else populations[side]))
    return dict(physical_sms=len(sms), side_populations=populations,
                active_per_side=[len(ranks[0]), len(ranks[1])])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base', default='http://127.0.0.1:8321')
    ap.add_argument('--arch', default='sm_103a')
    ap.add_argument('--evidence', type=Path, required=True)
    args = ap.parse_args()
    args.evidence.mkdir(parents=True, exist_ok=True)
    for name in ('dram_read_dual', 'dram_read_local70', 'dram_read_dual70', 'dram_read_dual_all'):
        post(args.base, 'recompile', dict(name=name, arch=args.arch,
             source=Path(__file__).with_name(name+'.cu').read_text(), need_ptx=False))
        post(args.base, 'plan', dict(name=name, function=name, format='toml',
             source=Path(__file__).with_name(name+'.toml').read_text()))
        result = post(args.base, 'sassrun', dict(name=name, function=name))
        (args.evidence / (name+'.json')).write_text(json.dumps(result, indent=2))
        if name != 'dram_read_dual':
            audit = check_audit(result, balanced=name.endswith('70'))
            print(audit, flush=True)
        ms = result['benchmark']['median_ms']
        checksums = {'dram_read_local70': 2*70*1024,
                     'dram_read_dual70': 2*140*1024,
                     'dram_read_dual': 2*4096*256}.get(name)
        if checksums is None:
            checksums = 2*audit['physical_sms']*1024
        checksum_bytes = checksums*4
        print(f'{name}: {ms:.6f} ms, {(2**30+checksum_bytes)/(ms*1e9):.3f} logical TB/s', flush=True)


if __name__ == '__main__':
    main()
