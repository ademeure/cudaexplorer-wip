// Explicit 8 independent 256-bit loads before consuming results.
extern "C" __global__ void dram_read_normal256_mlp8(const unsigned char* __restrict__ a,
 unsigned int* __restrict__ out,unsigned long long n_vec,unsigned long long magic){
 unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;
 unsigned stride=blockDim.x*gridDim.x;
 unsigned s0=0,s1=0,s2=0,s3=0,s4=0,s5=0,s6=0,s7=0;
 unsigned long long i=tid;
 #pragma unroll 1
 for(;i+7ull*stride<n_vec;i+=8ull*stride){
  unsigned v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32, v33, v34, v35, v36, v37, v38, v39, v40, v41, v42, v43, v44, v45, v46, v47, v48, v49, v50, v51, v52, v53, v54, v55, v56, v57, v58, v59, v60, v61, v62, v63;
  asm volatile("ld.global.nc.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%64];\nld.global.nc.v8.b32 {%8, %9, %10, %11, %12, %13, %14, %15}, [%65];\nld.global.nc.v8.b32 {%16, %17, %18, %19, %20, %21, %22, %23}, [%66];\nld.global.nc.v8.b32 {%24, %25, %26, %27, %28, %29, %30, %31}, [%67];\nld.global.nc.v8.b32 {%32, %33, %34, %35, %36, %37, %38, %39}, [%68];\nld.global.nc.v8.b32 {%40, %41, %42, %43, %44, %45, %46, %47}, [%69];\nld.global.nc.v8.b32 {%48, %49, %50, %51, %52, %53, %54, %55}, [%70];\nld.global.nc.v8.b32 {%56, %57, %58, %59, %60, %61, %62, %63}, [%71];" : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3), "=r"(v4), "=r"(v5), "=r"(v6), "=r"(v7), "=r"(v8), "=r"(v9), "=r"(v10), "=r"(v11), "=r"(v12), "=r"(v13), "=r"(v14), "=r"(v15), "=r"(v16), "=r"(v17), "=r"(v18), "=r"(v19), "=r"(v20), "=r"(v21), "=r"(v22), "=r"(v23), "=r"(v24), "=r"(v25), "=r"(v26), "=r"(v27), "=r"(v28), "=r"(v29), "=r"(v30), "=r"(v31), "=r"(v32), "=r"(v33), "=r"(v34), "=r"(v35), "=r"(v36), "=r"(v37), "=r"(v38), "=r"(v39), "=r"(v40), "=r"(v41), "=r"(v42), "=r"(v43), "=r"(v44), "=r"(v45), "=r"(v46), "=r"(v47), "=r"(v48), "=r"(v49), "=r"(v50), "=r"(v51), "=r"(v52), "=r"(v53), "=r"(v54), "=r"(v55), "=r"(v56), "=r"(v57), "=r"(v58), "=r"(v59), "=r"(v60), "=r"(v61), "=r"(v62), "=r"(v63) : "l"(a + (i+0ull*stride)*32), "l"(a + (i+1ull*stride)*32), "l"(a + (i+2ull*stride)*32), "l"(a + (i+3ull*stride)*32), "l"(a + (i+4ull*stride)*32), "l"(a + (i+5ull*stride)*32), "l"(a + (i+6ull*stride)*32), "l"(a + (i+7ull*stride)*32) : "memory");
  s0 ^= v0 ^ v8 ^ v16 ^ v24 ^ v32 ^ v40 ^ v48 ^ v56;
s1 ^= v1 ^ v9 ^ v17 ^ v25 ^ v33 ^ v41 ^ v49 ^ v57;
s2 ^= v2 ^ v10 ^ v18 ^ v26 ^ v34 ^ v42 ^ v50 ^ v58;
s3 ^= v3 ^ v11 ^ v19 ^ v27 ^ v35 ^ v43 ^ v51 ^ v59;
s4 ^= v4 ^ v12 ^ v20 ^ v28 ^ v36 ^ v44 ^ v52 ^ v60;
s5 ^= v5 ^ v13 ^ v21 ^ v29 ^ v37 ^ v45 ^ v53 ^ v61;
s6 ^= v6 ^ v14 ^ v22 ^ v30 ^ v38 ^ v46 ^ v54 ^ v62;
s7 ^= v7 ^ v15 ^ v23 ^ v31 ^ v39 ^ v47 ^ v55 ^ v63;
 }
 for(;i<n_vec;i+=stride){
        unsigned int v0, v1, v2, v3, v4, v5, v6, v7;
        asm volatile("ld.global.nc.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
            : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3), "=r"(v4), "=r"(v5), "=r"(v6), "=r"(v7) : "l"(a + i*32) : "memory");
        s0 ^= v0;
        s1 ^= v1;
        s2 ^= v2;
        s3 ^= v3;
        s4 ^= v4;
        s5 ^= v5;
        s6 ^= v6;
        s7 ^= v7;
    }

 unsigned long long signature=((unsigned long long)(s1^s3^s5^s7)<<32)|(s0^s2^s4^s6);
 if(signature==magic)out[tid]=1;
}
