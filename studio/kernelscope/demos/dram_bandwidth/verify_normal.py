#!/usr/bin/env python3
"""Check exact vector coverage, loop tails, all eight lanes and rare-store branches."""
import argparse
import os
from pathlib import Path
import subprocess
SOURCE=r'''
#include <cuda_runtime.h>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#define CU(x) do{auto e=(x);if(e!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(e));exit(2);}}while(0)
#include "reader.cuh"
int main(){
 const int threads=384;
 unsigned char *a;unsigned *out;
 CU(cudaMalloc(&a,8192*32));CU(cudaMalloc(&out,(threads+16)*4));
 int cases=0;
 for(unsigned long long n:{0ull,1ull,7ull,383ull,384ull,385ull,769ull,4097ull,8191ull}){
  std::vector<unsigned> input(8192*8);
  for(size_t i=0;i<input.size();i++){unsigned x=i+1;x^=x>>16;x*=0x7feb352d;x^=x>>15;input[i]=x;}
  std::vector<unsigned long long> sig(threads);
  for(int t=0;t<threads;t++)for(size_t i=t;i<n;i+=threads)for(int j=0;j<8;j++)sig[t]^=(unsigned long long)input[i*8+j]<<(32*(j%2));
  CU(cudaMemcpy(a,input.data(),input.size()*4,cudaMemcpyHostToDevice));
  for(unsigned long long magic:{0ull,0x6a09e667f3bcc909ull,(unsigned long long)sig[0]}){
   CU(cudaMemset(out,0,(threads+16)*4));dram_read_normal256<<<3,128>>>(a,out,n,magic);
   std::vector<unsigned> actual(threads+16);CU(cudaMemcpy(actual.data(),out,actual.size()*4,cudaMemcpyDeviceToHost));
   for(int t=0;t<threads+16;t++)if(actual[t]!=(unsigned)(t<threads&&sig[t]==magic)){fprintf(stderr,"coverage n=%llu t=%d\n",n,t);return 3;}
   cases++;
  }
 }
 for(int lane=0;lane<8;lane++){
  std::vector<unsigned> input(8);input[lane]=0x12345678;CU(cudaMemcpy(a,input.data(),32,cudaMemcpyHostToDevice));
  unsigned long long magic=0x12345678ull<<(32*(lane%2));
  CU(cudaMemset(out,0,(threads+16)*4));dram_read_normal256<<<3,128>>>(a,out,1,magic);
  std::vector<unsigned> actual(threads+16);CU(cudaMemcpy(actual.data(),out,actual.size()*4,cudaMemcpyDeviceToHost));
  for(int t=0;t<threads+16;t++)if(actual[t]!=(unsigned)(t==0))return 4;
  cases++;
 }
 printf("PASS: %d coverage, loop-tail, positive/negative magic and individual-lane cases; output guards intact.\n",cases);
 CU(cudaFree(a));CU(cudaFree(out));
}
'''
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
 (args.out/'reader.cuh').write_text(Path(__file__).with_name('dram_read_normal256.cu').read_text())
 (args.out/'verify.cu').write_text(SOURCE)
 subprocess.run(['nvcc','-O3','-arch=sm_103a',str(args.out/'verify.cu'),'-o',str(args.out/'verify')],check=True)
 subprocess.run([str(args.out/'verify')],check=True,env={**os.environ,'CUDA_MPS_PIPE_DIRECTORY':'/tmp/no-mps-bypass'})
if __name__=='__main__':main()
