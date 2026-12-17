#!/usr/bin/env python3
"""Compare explicit outstanding-load batches and cold/single/batched timing.

READ_TIMING=batch (default), single, or cold; cold duplicates KernelBox's
256 MiB memset + vector read scrub, outside each individually timed launch.
"""
import argparse,subprocess
from pathlib import Path
from tune_normal import HARNESS,kernel

def mlp_kernel(name, k):
    regs=', '.join(f'v{j}' for j in range(8*k))
    cons=', '.join(f'"=r"(v{j})' for j in range(8*k))
    asm=[]
    for i in range(k):
        asm.append(f'ld.global.nc.v8.b32 {{{", ".join("%"+str(8*i+j) for j in range(8))}}}, [%{8*k+i}];')
    addresses=', '.join(f'"l"(a + (i+{j}ull*stride)*32)' for j in range(k))
    loads='\\n'.join(asm)
    acc='\n'.join(f's{j} ^= '+ ' ^ '.join(f'v{8*i+j}' for i in range(k))+';' for j in range(8))
    tail=kernel('tail',8,1,'nc')
    tail=tail[tail.index('        unsigned int v0'):tail.index('    unsigned long long signature')]
    # tail includes the closing loop brace.
    return f'''// Explicit {k} independent 256-bit loads before consuming results.
extern "C" __global__ void {name}(const unsigned char* __restrict__ a,
 unsigned int* __restrict__ out,unsigned long long n_vec,unsigned long long magic){{
 unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;
 unsigned stride=blockDim.x*gridDim.x;
 unsigned s0=0,s1=0,s2=0,s3=0,s4=0,s5=0,s6=0,s7=0;
 unsigned long long i=tid;
 #pragma unroll 1
 for(;i+{k-1}ull*stride<n_vec;i+={k}ull*stride){{
  unsigned {regs};
  asm volatile("{loads}" : {cons} : {addresses} : "memory");
  {acc}
 }}
 for(;i<n_vec;i+=stride){{
{tail}
 unsigned long long signature=((unsigned long long)(s1^s3^s5^s7)<<32)|(s0^s2^s4^s6);
 if(signature==magic)out[tid]=1;
}}
'''

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
 sources=[kernel('read_w8_u4_nc',8,4,'nc')];names=['read_w8_u4_nc']
 for k in [2,4,8,16]:
  name=f'read_mlp{k}';names.append(name);sources.append(mlp_kernel(name,k))
 (args.out/'candidates.cuh').write_text('\n'.join(sources))
 harness=HARNESS.replace('CANDIDATE_ROWS',',\n'.join(f'{{"{name}",(const void*){name},32}}' for name in names))
 extra=r'''
__global__ void scrub(unsigned *buf,unsigned n){
 unsigned n4=n>>2,stride=gridDim.x*blockDim.x,i=blockIdx.x*blockDim.x+threadIdx.x;
 const uint4* p=(const uint4*)buf;uint4 v={0,0,0,0};
 for(;i<n4;i+=stride){uint4 t=p[i];v.x^=t.x;v.y^=t.y;v.z^=t.z;v.w^=t.w;}
 if(threadIdx.x==0&&blockIdx.x==0)buf[0]=v.x^v.y^v.z^v.w;
}
'''
 harness=harness.replace('struct Candidate',extra+'\nstruct Candidate',1)
 harness=harness.replace('cudaEvent_t begin,end;', '''const char* mode=getenv("READ_TIMING");if(!mode)mode="batch";
  unsigned* flush=nullptr;if(!strcmp(mode,"cold"))CU(cudaMalloc(&flush,256ull<<20));
  fprintf(stderr,"Timing %s\\n",mode);
  cudaEvent_t begin,end;''')
 harness=harness.replace('void* params[]={&a,&out,&n,&magic};', '''int resident=0;CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,c.f,block,0));
      if(!resident)continue;
      void* params[]={&a,&out,&n,&magic};''')
 start=harness.index('      for(int r=0;r<repeats;r++) {');end=harness.index('      std::sort(times',start)
 harness=harness[:start]+'''      if(!strcmp(mode,"batch")) {
'''+harness[start:end]+'''      }else for(int r=0;r<repeats*iters;r++){
        if(flush){CU(cudaMemset(flush,0,256ull<<20));scrub<<<2048,256>>>(flush,(256ull<<20)/4);}
        CU(cudaEventRecord(begin));CU(cudaLaunchKernel(c.f,dim3(grid),dim3(block),params,0,0));
        CU(cudaEventRecord(end));CU(cudaEventSynchronize(end));float ms;CU(cudaEventElapsedTime(&ms,begin,end));times.push_back(ms);
      }
'''+harness[end:]
 (args.out/'sweep.cu').write_text(harness)
 subprocess.run(['nvcc','-O3','-lineinfo','-arch=sm_103a',str(args.out/'sweep.cu'),'-o',str(args.out/'sweep')],check=True)
if __name__=='__main__':main()
