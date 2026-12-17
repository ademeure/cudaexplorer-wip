extern "C" __global__ void k(
    const float *input, float *output, unsigned int rows, unsigned int cols
) {
    __shared__ double s_sum[256], s_sq[256];
    unsigned int row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    const float *ri = input + row * cols;
    double ls = 0.0;
    for (unsigned int j = tid * 4; j < cols; j += blockDim.x * 4) {
        float x0, x1, x2, x3;
        asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(x0), "=f"(x1), "=f"(x2), "=f"(x3) : "l"(ri + j));
        double d0 = (double)x0, d1 = (double)x1, d2 = (double)x2, d3 = (double)x3;
        asm("add.rn.f64 %0, %0, %1;" : "+d"(ls) : "d"(d0));
        asm("add.rn.f64 %0, %0, %1;" : "+d"(ls) : "d"(d1));
        asm("add.rn.f64 %0, %0, %1;" : "+d"(ls) : "d"(d2));
        asm("add.rn.f64 %0, %0, %1;" : "+d"(ls) : "d"(d3));
    }
    s_sum[tid] = ls; __syncthreads();
    for (unsigned int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (tid < k) { double u;
            asm("add.rn.f64 %0, %1, %2;" : "=d"(u) : "d"(s_sum[tid]), "d"(s_sum[tid+k]));
            s_sum[tid] = u; }
        __syncthreads();
    }
    double mean = s_sum[0] / (double)cols;
    __syncthreads();
    double lsq = 0.0;
    for (unsigned int j = tid * 4; j < cols; j += blockDim.x * 4) {
        float x0, x1, x2, x3;
        asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(x0), "=f"(x1), "=f"(x2), "=f"(x3) : "l"(ri + j));
        double d0 = (double)x0 - mean, d1 = (double)x1 - mean;
        double d2 = (double)x2 - mean, d3 = (double)x3 - mean;
        double sq;
        asm("mul.rn.f64 %0, %1, %1;" : "=d"(sq) : "d"(d0)); asm("add.rn.f64 %0, %0, %1;" : "+d"(lsq) : "d"(sq));
        asm("mul.rn.f64 %0, %1, %1;" : "=d"(sq) : "d"(d1)); asm("add.rn.f64 %0, %0, %1;" : "+d"(lsq) : "d"(sq));
        asm("mul.rn.f64 %0, %1, %1;" : "=d"(sq) : "d"(d2)); asm("add.rn.f64 %0, %0, %1;" : "+d"(lsq) : "d"(sq));
        asm("mul.rn.f64 %0, %1, %1;" : "=d"(sq) : "d"(d3)); asm("add.rn.f64 %0, %0, %1;" : "+d"(lsq) : "d"(sq));
    }
    s_sq[tid] = lsq; __syncthreads();
    for (unsigned int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (tid < k) { double u;
            asm("add.rn.f64 %0, %1, %2;" : "=d"(u) : "d"(s_sq[tid]), "d"(s_sq[tid+k]));
            s_sq[tid] = u; }
        __syncthreads();
    }
    if (tid == 0) {
        float out = (cols > 1) ? (float)(s_sq[0] / (double)(cols - 1)) : 0.0f;
        output[row] = out;
    }
}
