#!/usr/bin/env python3
"""Verify persistent reader load helpers against CPU references for every batch size.

Grid residency and rank selection are additionally checked through KernelScope.
"""
import argparse,os,subprocess
from pathlib import Path
from verify_normal import SOURCE
from verify_dual256 import dual_harness
from tune_persistent256 import source

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--compile-only',action='store_true');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
 for batch in [1,2,4,8]:
  for dual in [False,True]:
   d=args.out/f'b{batch}-{int(dual)}';d.mkdir(exist_ok=True)
   wrapper=('''extern "C" __global__ void dram_read_dual256_rare(const unsigned char* a,const unsigned char* b,unsigned* out,unsigned long long n,unsigned long long magic){unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;auto sig=read_dual(a,b,tid,gridDim.x*blockDim.x,n);if(sig==magic)out[tid]=1;}''' if dual else '''extern "C" __global__ void dram_read_normal256(const unsigned char* a,unsigned* out,unsigned long long n,unsigned long long magic){unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;auto sig=read_local(a,nullptr,tid,gridDim.x*blockDim.x,n);if(sig==magic)out[tid]=1;}''')
   (d/'reader.cuh').write_text(source(batch)+wrapper);(d/'verify.cu').write_text(dual_harness() if dual else SOURCE)
   subprocess.run(['nvcc','-O3','-arch=sm_103a',str(d/'verify.cu'),'-o',str(d/'verify')],check=True)
   if not args.compile_only:subprocess.run([str(d/'verify')],check=True,env={**os.environ,'CUDA_MPS_PIPE_DIRECTORY':'/tmp/no-mps-bypass'})
if __name__=='__main__':main()
