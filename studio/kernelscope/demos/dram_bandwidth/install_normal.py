#!/usr/bin/env python3
"""Install the tuned 256-bit readers and their launch defaults locally."""
import argparse
import json
import tomllib
from pathlib import Path
import h5py
import numpy as np
from install_sides import post

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base',default='http://127.0.0.1:8321')
    ap.add_argument('--evidence',type=Path,required=True)
    ap.add_argument('--name',default='dram_read_normal256',choices=['dram_read_normal256','dram_read_normal256_mlp8','dram_read_dual256_rare','dram_read_persistent256_rare'])
    ap.add_argument('--repeats',type=int,default=3)
    args=ap.parse_args();args.evidence.mkdir(parents=True,exist_ok=True)
    name=args.name;root=Path(__file__).parent
    source=(root/(name+'.toml')).read_text();plan=tomllib.loads(source)
    post(args.base,'recompile',dict(name=name,arch='sm_103a',source=(root/(name+'.cu')).read_text(),need_ptx=False))
    info=post(args.base,'plan',dict(name=name,function=name))
    directory=Path(info['path']).parent
    if not directory.parent.is_dir():raise RuntimeError('Run on CUDA Explorer server host')
    directory.mkdir(exist_ok=True)
    with h5py.File(directory/'no_store_ref.h5','w') as h:
        h.create_dataset('out',shape=(plan["args"]["out"]["n"],),dtype=np.uint32,fillvalue=0,chunks=True,compression='gzip')
    post(args.base,'plan',dict(name=name,function=name,source=source,format='toml'))
    for i in range(args.repeats):
        r=post(args.base,'sassrun',dict(name=name,function=name))
        (args.evidence/f'kernelscope-{i}.json').write_text(json.dumps(r,indent=2))
        assert r.get('expected_verdict',{}).get('pass') is True,r.get('expected_verdict')
        ms=r['benchmark']['median_ms'];print(dict(median_ms=ms,read_TB_s=plan["dims"]["nbytes"]*(2 if "a1" in plan["args"] else 1)/(ms*1e9)),flush=True)
if __name__=='__main__':main()
