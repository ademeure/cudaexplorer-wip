"""Prepare a small correctness/performance acceptance case; does not run a GPU.

The deliberately unoptimized baseline checks the winner-validation path. It
is not evidence of gains over normal PTXAS defaults on production kernels.
Run this with the KernelBox Python environment and CUDA 13.5 on PATH.
"""
import argparse
import base64
import json
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--arch', default='sm_100a')
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=False)
source = Path(__file__).with_name('integer_mix.cu')
ptx, cubin = args.out / 'kernel.ptx', args.out / 'baseline.cubin'
subprocess.run(['nvcc', '-arch=' + args.arch, '-ptx', '-lineinfo', str(source), '-o', str(ptx)], check=True)
subprocess.run(['ptxas', '-arch=' + args.arch, '-O0', '-lineinfo', str(ptx), '-o', str(cubin)], check=True)
request = {
    'label': 'Integer mix acceptance (O0 baseline)',
    'ptx': ptx.read_text(), 'arch': args.arch, 'ptxas_flags': ['-O3'],
    'cases': [{
        'item': {
            'cubins': [base64.b64encode(cubin.read_bytes()).decode()],
            'func_names': ['ciq_acceptance'],
            'outputs': [{'spec': 'int32;n=65536', 'seed': {'fill': 'zeros'}}],
            'plan': {'steps': [{'kernel': 0, 'grid': [256, 1, 1], 'block': [256, 1, 1],
                                'params': [{'ptr': 'output', 'idx': 0}]}]},
            'benchmark': {'benchtime': .1, 'warmup': 10, 'l2_mode': 'memset_read'},
        },
        'compare_outputs': [0],
    }],
    'budget': {'trials': 6, 'seconds': 300, 'holdout_rounds': 4},
    'search_space': {'pool_size': 6, 'generations': 1},
}
path = args.out / 'request.json'
path.write_text(json.dumps(request, indent=2) + '\n')
print(f'Prepared {path}; start it with kbox compileiq start --request {path} --gpu GPU_TYPE --wait')
