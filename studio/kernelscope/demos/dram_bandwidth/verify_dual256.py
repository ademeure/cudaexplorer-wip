#!/usr/bin/env python3
"""CPU reference checks for both dual-reader inputs, all lanes, loop tails and guards."""
import argparse,os,subprocess
from pathlib import Path
from verify_normal import SOURCE

def dual_harness():
 s=SOURCE.replace('unsigned char *a;','unsigned char *a,*b;').replace('CU(cudaMalloc(&a,8192*32));','CU(cudaMalloc(&a,8192*32));CU(cudaMalloc(&b,8192*32));').replace('std::vector<unsigned> input(8192*8);','std::vector<unsigned> input(8192*8),input_b(8192*8);').replace('input[i]=x;','input[i]=x;input_b[i]=x*0x846ca68bU+17;').replace('(unsigned long long)input[i*8+j]','(unsigned long long)(input[i*8+j]^input_b[i*8+j])').replace('CU(cudaMemcpy(a,input.data(),input.size()*4,cudaMemcpyHostToDevice));','CU(cudaMemcpy(a,input.data(),input.size()*4,cudaMemcpyHostToDevice));CU(cudaMemcpy(b,input_b.data(),input_b.size()*4,cudaMemcpyHostToDevice));').replace('dram_read_normal256<<<3,128>>>(a,out,','dram_read_dual256_rare<<<3,128>>>(a,b,out,').replace('for(int lane=0;lane<8;lane++){','for(int side=0;side<2;side++)for(int lane=0;lane<8;lane++){\n  CU(cudaMemset(a,0,32));CU(cudaMemset(b,0,32));').replace('CU(cudaMemcpy(a,input.data(),32,cudaMemcpyHostToDevice));','CU(cudaMemcpy(side?b:a,input.data(),32,cudaMemcpyHostToDevice));').replace('CU(cudaFree(a));','CU(cudaFree(a));CU(cudaFree(b));')
 return s

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
 s=dual_harness()
 (args.out/'reader.cuh').write_text(Path(__file__).with_name('dram_read_dual256_rare.cu').read_text());(args.out/'verify.cu').write_text(s)
 subprocess.run(['nvcc','-O3','-arch=sm_103a',str(args.out/'verify.cu'),'-o',str(args.out/'verify')],check=True)
 subprocess.run([str(args.out/'verify')],check=True,env={**os.environ,'CUDA_MPS_PIPE_DIRECTORY':'/tmp/no-mps-bypass'})
if __name__=='__main__':main()
