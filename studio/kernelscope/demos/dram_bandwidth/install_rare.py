#!/usr/bin/env python3
"""Install conditional-store readers on the KernelScope server host.

Uses the local server's plan directory to write a compressed constant H5
reference. Run with the studio venv (numpy/h5py); remote filesystems are not
supported. Runtime output checks and reference setup are outside benchmark
kernel timing. All four kernels receive runnable saved TOML plans.
"""
import argparse
import json
import re
from pathlib import Path
import h5py
import numpy as np
from install_sides import post

NAMES = ('dram_read_dual_rare', 'dram_read_local70_rare',
         'dram_read_dual70_rare', 'dram_read_dual_all_rare')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base', default='http://127.0.0.1:8321')
    ap.add_argument('--arch', default='sm_103a')
    ap.add_argument('--evidence', type=Path, required=True)
    args = ap.parse_args()
    args.evidence.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in NAMES:
        post(args.base, 'recompile', dict(name=name, arch=args.arch,
             source=Path(__file__).with_name(name+'.cu').read_text(), need_ptx=False))
        info = post(args.base, 'plan', dict(name=name, function=name))
        directory = Path(info['path']).parent
        # Do not guess a remote filesystem location: its artifact directory
        # must already exist on the machine running this installer.
        if not directory.parent.is_dir():
            raise RuntimeError('Run install_rare.py on the CUDA Explorer server host')
        directory.mkdir(exist_ok=True)
        source = Path(__file__).with_name(name+'.toml').read_text()
        count = int(re.search(r'out = \{ fill = "constant", n = (\d+)', source)[1])
        with h5py.File(directory/'no_store_ref.h5', 'w') as h:
            h.create_dataset('out', data=np.full(count, -99, np.float32), compression='gzip')
        post(args.base, 'plan', dict(name=name, function=name, source=source, format='toml'))
        result = post(args.base, 'sassrun', dict(name=name, function=name))
        (args.evidence/(name+'.json')).write_text(json.dumps(result, indent=2))
        assert result.get('expected_verdict', {}).get('pass') is True, result.get('expected_verdict')
        ms = result['benchmark']['median_ms']
        row = dict(name=name, median_ms=ms, read_TB_s=2**30/(ms*1e9),
                   no_checksum_writes=True, run_id=result['run_id'],
                   cubin_sha256=result['cubin_sha256'])
        rows.append(row)
        (args.evidence/'rare-summary.json').write_text(json.dumps(rows, indent=2))
        print(row, flush=True)


if __name__ == '__main__':
    main()
