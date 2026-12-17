#!/usr/bin/env python3
"""Generate non-side-aware DRAM read candidates and a cudaMalloc-only harness.

Run this on the B300 with the CUDA toolkit. The generated program accepts
GiB, optional exact candidate id, optional grid and block, and repetitions.
It always uses the full GPU (set CUDA_MPS_PIPE_DIRECTORY before running).
All loaded lanes feed a runtime 64-bit equality guarding a rare store.
"""
import argparse
import json
from pathlib import Path
import subprocess

POLICIES = {'ca': '.ca', 'cg': '.cg', 'cs': '.cs', 'nc': '.nc',
            'ef': '.L1::evict_first.L2::evict_first',
            'na': '.nc.L1::no_allocate', 'ncef': '.nc.L2::evict_first'}


def kernel(name, width, unroll, policy):
    outputs = ', '.join(f'%{j}' for j in range(width))
    constraints = ', '.join(f'"=r"(v{j})' for j in range(width))
    decl = ', '.join(f'v{j}' for j in range(width))
    accum = '\n'.join(f'        s{j} ^= v{j};' for j in range(width))
    sums = ', '.join(f's{j}=0' for j in range(width))
    lo = ' ^ '.join(f's{j}' for j in range(0, width, 2))
    hi = ' ^ '.join(f's{j}' for j in range(1, width, 2))
    return f'''// {width*32}-bit {policy} loads; {unroll}-way unrolling.
// a is 32-byte aligned; n_vec counts {width*4}-byte vectors.
extern "C" __global__ void {name}(const unsigned char* __restrict__ a,
    unsigned int* __restrict__ out, unsigned long long n_vec,
    unsigned long long magic) {{
    unsigned int tid = blockIdx.x*blockDim.x + threadIdx.x;
    unsigned int stride = blockDim.x*gridDim.x;
    unsigned int {sums};
    #pragma unroll {unroll}
    for (unsigned long long i = tid; i < n_vec; i += stride) {{
        unsigned int {decl};
        asm volatile("ld.global{POLICIES[policy]}.v{width}.b32 {{{outputs}}}, [%{width}];"
            : {constraints} : "l"(a + i*{width*4}) : "memory");
{accum}
    }}
    unsigned long long signature = (static_cast<unsigned long long>({hi}) << 32) | ({lo});
    if (signature == magic) out[tid] = 1;
}}
'''


HARNESS = r'''
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>
#define CU(call) do { cudaError_t e=(call); if(e!=cudaSuccess){fprintf(stderr,"%s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(2);} } while(0)
#include "candidates.cuh"
__global__ void init_bytes(unsigned int* p, unsigned long long n) {
  for (unsigned long long i=blockIdx.x*(unsigned long long)blockDim.x+threadIdx.x; i<n; i+=(unsigned long long)gridDim.x*blockDim.x) {
    unsigned int x=(unsigned int)i ^ (unsigned int)(i>>32) ^ 0x9e3779b9u;
    x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; x^=x>>16;
    p[i]=x;
  }
}
struct Candidate {const char* name; const void* f; int bytes;};
Candidate candidates[]={ CANDIDATE_ROWS };
int main(int argc,char**argv) {
  double gib=argc>1?atof(argv[1]):4;
  const char* match=argc>2?argv[2]:"all";
  int chosen_grid=argc>3?atoi(argv[3]):0, chosen_block=argc>4?atoi(argv[4]):0;
  int repeats=argc>5?atoi(argv[5]):3;
  size_t bytes=(size_t)(gib*(1ull<<30));
  bytes=(bytes/32)*32;
  cudaDeviceProp prop; CU(cudaGetDeviceProperties(&prop,0));
  if(prop.multiProcessorCount!=148){fprintf(stderr,"Expected full B300 (148 SMs), got %s/%d SMs. Set MPS bypass.\n",prop.name,prop.multiProcessorCount);return 2;}
  fprintf(stderr,"GPU %s, SMs %d, allocation cudaMalloc, bytes %zu\n",prop.name,prop.multiProcessorCount,bytes);
  unsigned char* a; unsigned int* out;
  CU(cudaMalloc(&a,bytes)); CU(cudaMalloc(&out,256ull<<20));
  CU(cudaMemset(out,0,256ull<<20));
  init_bytes<<<4096,256>>>((unsigned int*)a,bytes/4); CU(cudaDeviceSynchronize());
  cudaEvent_t begin,end; CU(cudaEventCreate(&begin));CU(cudaEventCreate(&end));
  unsigned long long magic=0x6a09e667f3bcc909ull;
  for(auto &c:candidates) {
    if(strcmp(match,"all")&&strcmp(c.name,match))continue;
    unsigned long long n=bytes/c.bytes;
    cudaFuncAttributes attr;CU(cudaFuncGetAttributes(&attr,c.f));
    for(int block:{128,256,512,1024})for(int grid:{512,1024,2048,4096,8192,16384,32768,65536}) {
      if(chosen_grid&&grid!=chosen_grid)continue;
      if(chosen_block&&block!=chosen_block)continue;
      void* params[]={&a,&out,&n,&magic};
      for(int i=0;i<3;i++)CU(cudaLaunchKernel(c.f,dim3(grid),dim3(block),params,0,0));
      CU(cudaEventRecord(begin));CU(cudaLaunchKernel(c.f,dim3(grid),dim3(block),params,0,0));CU(cudaEventRecord(end));CU(cudaEventSynchronize(end));
      float one;CU(cudaEventElapsedTime(&one,begin,end));
      int iters=std::max(3,std::min(128,(int)(8/std::max(0.01f,one))));
      std::vector<float> times;
      for(int r=0;r<repeats;r++) {
        CU(cudaEventRecord(begin));
        for(int j=0;j<iters;j++)CU(cudaLaunchKernel(c.f,dim3(grid),dim3(block),params,0,0));
        CU(cudaEventRecord(end));CU(cudaEventSynchronize(end));
        float ms;CU(cudaEventElapsedTime(&ms,begin,end));times.push_back(ms/iters);
      }
      std::sort(times.begin(),times.end());float ms=times[times.size()/2];
      printf("{\"name\":\"%s\",\"bytes\":%zu,\"grid\":%d,\"block\":%d,\"registers\":%d,\"local_bytes\":%zu,\"median_ms\":%.8f,\"TB_s\":%.6f,\"min_ms\":%.8f,\"max_ms\":%.8f}\n",c.name,bytes,grid,block,attr.numRegs,attr.localSizeBytes,ms,bytes/(ms*1e9),times.front(),times.back());fflush(stdout);
    }
  }
  // A full scan, not just a head sample: none of the benchmark stores fired.
  std::vector<unsigned int> check((256ull<<20)/4);CU(cudaMemcpy(check.data(),out,256ull<<20,cudaMemcpyDeviceToHost));
  for(auto v:check)if(v){fprintf(stderr,"Unexpected magic hit / output write\n");return 3;}
  fprintf(stderr,"All 256 MiB of output remained unchanged.\n");
  CU(cudaFree(a));CU(cudaFree(out));return 0;
}
'''


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    rows=[];sources=[];manifest=[]
    for width in (2,4,8):
        for unroll in (1,4,8):
            for policy in POLICIES:
                if width != 8 and policy in ('ef', 'ncef'):
                    continue  # L2 eviction modifiers require 256-bit vector loads.
                name=f'read_w{width}_u{unroll}_{policy}'
                sources.append(kernel(name,width,unroll,policy))
                rows.append(f'{{"{name}",(const void*){name},{width*4}}}')
                manifest.append(dict(name=name,width=width,unroll=unroll,policy=policy))
    (args.out/'candidates.cuh').write_text('\n'.join(sources))
    (args.out/'sweep.cu').write_text(HARNESS.replace('CANDIDATE_ROWS',',\n'.join(rows)))
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    subprocess.run(['nvcc','-O3','-lineinfo','-arch=sm_103a',str(args.out/'sweep.cu'),'-o',str(args.out/'sweep')],check=True)


if __name__=='__main__':main()
