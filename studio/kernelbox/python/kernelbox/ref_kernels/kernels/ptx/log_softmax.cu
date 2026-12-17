extern "C" __global__ void k(
    const float *input, float *output, unsigned int rows, unsigned int cols
) {
    __shared__ float sdata[256];
    unsigned int row = blockIdx.x, tid = threadIdx.x;
    const float *ri = input + row * cols;
    float *ro = output + row * cols;
    float v;
    asm("mov.b32 %0, 0xff800000;" : "=f"(v));
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float x;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(x) : "l"(ri + j));
        asm("max.f32 %0, %0, %1;" : "+f"(v) : "f"(x));
    }
    sdata[tid] = v; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            float u;
            asm("max.f32 %0, %1, %2;" : "=f"(u) : "f"(sdata[tid]), "f"(sdata[tid+s]));
            sdata[tid] = u;
        }
        __syncthreads();
    }
    float row_max = sdata[0];
    __syncthreads();
    float lsum = 0.0f;
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float x, d;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(x) : "l"(ri + j));
        asm("sub.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(x), "f"(row_max));
        float e = expf(d);
        asm("add.rn.f32 %0, %0, %1;" : "+f"(lsum) : "f"(e));
    }
    sdata[tid] = lsum; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            float u;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(u) : "f"(sdata[tid]), "f"(sdata[tid+s]));
            sdata[tid] = u;
        }
        __syncthreads();
    }
    float log_sum = logf(sdata[0]);
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float x, d, out;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(x) : "l"(ri + j));
        asm("sub.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(x), "f"(row_max));
        asm("sub.rn.f32 %0, %1, %2;" : "=f"(out) : "f"(d), "f"(log_sum));
        asm volatile("st.global.b32 [%0], %1;" :: "l"(ro + j), "f"(out));
    }
}
