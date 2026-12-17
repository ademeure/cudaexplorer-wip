extern "C" __global__ void k(
    const float *input, const float *weight, const float *bias, float *output,
    unsigned int N, unsigned int C, unsigned int HW, unsigned int G, float eps,
    int has_w, int has_b
) {
    unsigned int ng = blockIdx.x;
    unsigned int n = ng / G, g = ng % G;
    unsigned int tid = threadIdx.x;
    unsigned int CpG = C / G;
    unsigned int group_size = CpG * HW;
    __shared__ double s_sum[256], s_sq[256];
    double ls = 0.0;
    for (unsigned int i = tid; i < group_size; i += blockDim.x) {
        unsigned int c = g * CpG + i / HW;
        unsigned int hw = i % HW;
        float v;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(input + n*C*HW + c*HW + hw));
        double dv = (double)v;
        asm("add.rn.f64 %0, %0, %1;" : "+d"(ls) : "d"(dv));
    }
    s_sum[tid] = ls; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) { double u;
            asm("add.rn.f64 %0, %1, %2;" : "=d"(u) : "d"(s_sum[tid]), "d"(s_sum[tid+s]));
            s_sum[tid] = u; }
        __syncthreads();
    }
    double mean = s_sum[0] / (double)group_size;
    __syncthreads();
    double lsq = 0.0;
    for (unsigned int i = tid; i < group_size; i += blockDim.x) {
        unsigned int c = g * CpG + i / HW;
        unsigned int hw = i % HW;
        float v;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(input + n*C*HW + c*HW + hw));
        double d = (double)v - mean;
        double dd;
        asm("mul.rn.f64 %0, %1, %2;" : "=d"(dd) : "d"(d), "d"(d));
        asm("add.rn.f64 %0, %0, %1;" : "+d"(lsq) : "d"(dd));
    }
    s_sq[tid] = lsq; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) { double u;
            asm("add.rn.f64 %0, %1, %2;" : "=d"(u) : "d"(s_sq[tid]), "d"(s_sq[tid+s]));
            s_sq[tid] = u; }
        __syncthreads();
    }
    double rstd;
    double vv = s_sq[0] / (double)group_size + (double)eps;
    asm("rsqrt.approx.f64 %0, %1;" : "=d"(rstd) : "d"(vv));
    for (unsigned int i = tid; i < group_size; i += blockDim.x) {
        unsigned int c = g * CpG + i / HW;
        unsigned int hw = i % HW;
        unsigned int idx = n*C*HW + c*HW + hw;
        float v, w = 1.0f, b = 0.0f;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(input + idx));
        if (has_w) asm volatile("ld.global.b32 %0, [%1];" : "=f"(w) : "l"(weight + c));
        if (has_b) asm volatile("ld.global.b32 %0, [%1];" : "=f"(b) : "l"(bias + c));
        double o = ((double)v - mean) * rstd * (double)w + (double)b;
        float rf = (float)o;
        asm volatile("st.global.b32 [%0], %1;" :: "l"(output + idx), "f"(rf));
    }
}
