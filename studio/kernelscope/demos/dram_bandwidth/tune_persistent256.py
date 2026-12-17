#!/usr/bin/env python3
"""Generate batched 256-bit persistent readers; same kernel supports three SM policies."""
from pathlib import Path
import argparse,subprocess

NAME='dram_read_persistent256_rare'

def reader(batch,dual):
 streams=2 if dual else 1;k=batch*streams
 def body(b):
  n=b*streams
  regs=',\n    '.join(', '.join(f'v{8*x+j}' for j in range(8)) for x in range(n))
  constraints=',\n    '.join(', '.join(f'"=r"(v{8*x+j})' for j in range(8)) for x in range(n))
  loads='\\n"\n    "'.join(f'ld.global.nc.v8.b32 {{{", ".join("%"+str(8*x+j) for j in range(8))}}}, [%{8*n+x}];' for x in range(n))
  addresses=', '.join(f'"l"({"b" if dual and x%2 else "a"}+(i+{x//streams}ull*stride)*32)' for x in range(n))
  sums='\n'.join(f's{j} ^= '+ ' ^ '.join(f'v{8*x+j}' for x in range(n))+';' for j in range(8))
  return f'unsigned {regs};\nasm volatile("{loads}" : {constraints} : {addresses} : "memory");\n{sums}'
 return f'''__device__ __forceinline__ unsigned long long read_{'dual' if dual else 'local'}(
 const unsigned char* a,const unsigned char* b,unsigned tid,unsigned stride,unsigned long long n_vec){{
 unsigned s0=0,s1=0,s2=0,s3=0,s4=0,s5=0,s6=0,s7=0;
 unsigned long long i=tid;
 #pragma unroll 1
 for(;i+{batch-1}ull*stride<n_vec;i+={batch}ull*stride){{{body(batch)}}}
 for(;i<n_vec;i+=stride){{{body(1)}}}
 return ((unsigned long long)(s1^s3^s5^s7)<<32)|(s0^s2^s4^s6);
}}
'''

def source(batch, local_batch=None):
 return '''// Persistent 256-bit reader. One cooperative resident block per physical SM.
// mode: 0 = all SMs/both buffers; 1 = 70+70/both; 2 = 70+70/local only.
// Runtime-magic output stores; audit disabled for timing. Grid sync writes control state.
#include <cuda_runtime.h>
#include <cooperative_groups.h>
'''+reader(batch,True)+reader(local_batch or batch,False)+f'''
extern "C" __global__ void {NAME}(
 const unsigned char* __restrict__ a0,const unsigned char* __restrict__ a1,
 const unsigned char* __restrict__ sm_side,unsigned* __restrict__ out,
 unsigned* __restrict__ audit,unsigned long long n_vec,unsigned long long magic,
 unsigned mode,unsigned audit_enabled){{
 extern __shared__ volatile unsigned char residency[];
 if(threadIdx.x==0)residency[0]=0;
 auto grid=cooperative_groups::this_grid();
 if(!grid.is_valid()||mode>2){{asm volatile("trap;");return;}}
 if(threadIdx.x==0){{
  unsigned total=0,eligible[2]={{0,0}};
  for(unsigned j=0;j<256;j++){{unsigned e=sm_side[j];if(e!=255){{total++;if((e&127)<70)eligible[e>>7]++;}}}}
  if(gridDim.x!=total||(mode&&(eligible[0]!=70||eligible[1]!=70)))asm volatile("trap;");
 }}
 grid.sync();
 unsigned smid;asm volatile("mov.u32 %0, %%smid;":"=r"(smid));
 if(smid>=256){{asm volatile("trap;");return;}}
 unsigned e=sm_side[smid];if(e==255){{asm volatile("trap;");return;}}
 if(threadIdx.x==0&&audit_enabled)audit[blockIdx.x]=(smid<<8)|e;
 unsigned rank=e&127,side=e>>7;
 if(mode&&rank>=70)return;
 unsigned out_tid=(mode?(side*70+rank):blockIdx.x)*blockDim.x+threadIdx.x;
 unsigned tid=(mode==2?rank*blockDim.x+threadIdx.x:out_tid);
 unsigned stride=(mode==2?70:mode==1?140:gridDim.x)*blockDim.x;
 unsigned long long signature=mode==2?read_local(side?a1:a0,nullptr,tid,stride,n_vec):read_dual(a0,a1,tid,stride,n_vec);
 if(signature==magic)out[out_tid]=1;
}}
'''

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
 for batch in [1,2,4,8]:
  p=args.out/f'batch{batch}.cu';p.write_text(source(batch))
  c=subprocess.run(['nvcc','-O3','-lineinfo','-arch=sm_103a','-cubin','-Xptxas=-v',str(p),'-o',str(p.with_suffix('.cubin'))],capture_output=True,text=True,check=True)
  p.with_suffix('.log').write_text(c.stderr);print(batch,c.stderr,flush=True)
if __name__=='__main__':main()
