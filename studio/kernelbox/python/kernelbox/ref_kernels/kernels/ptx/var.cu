extern "C" __global__ void k(
    const float *input, float *output, unsigned int rows, unsigned int cols
) {
    __shared__ double s_sum[256], s_sq[256];
    unsigned int row = blockIdx.x, tid = threadIdx.x;
    const float *ri = input + row * cols;
    double ls = 0.0;
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float v;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(ri + j));
        double dv = (double)v;
        asm("add.rn.f64 %0, %0, %1;" : "+d"(ls) : "d"(dv));
    }
    s_sum[tid] = ls; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            double u;
            asm("add.rn.f64 %0, %1, %2;" : "=d"(u) : "d"(s_sum[tid]), "d"(s_sum[tid+s]));
            s_sum[tid] = u;
        }
        __syncthreads();
    }
    double mean = s_sum[0] / (double)cols;
    __syncthreads();
    double lsq = 0.0;
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float v;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(ri + j));
        double d = (double)v - mean;
        double dd;
        asm("mul.rn.f64 %0, %1, %2;" : "=d"(dd) : "d"(d), "d"(d));
        asm("add.rn.f64 %0, %0, %1;" : "+d"(lsq) : "d"(dd));
    }
    s_sq[tid] = lsq; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            double u;
            asm("add.rn.f64 %0, %1, %2;" : "=d"(u) : "d"(s_sq[tid]), "d"(s_sq[tid+s]));
            s_sq[tid] = u;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float out = (cols > 1) ? (float)(s_sq[0] / (double)(cols - 1)) : 0.0f;
        asm volatile("st.global.b32 [%0], %1;" :: "l"(output + row), "f"(out));
    }
}
