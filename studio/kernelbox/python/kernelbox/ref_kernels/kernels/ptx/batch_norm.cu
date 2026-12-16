extern "C" __global__ void k(
    const float *input, const float *weight, const float *bias,
    const float *mean, const float *var, float *output,
    unsigned int N, unsigned int C, unsigned int HW, float eps
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int c = (idx / HW) % C;
    float x, m, v, w, b;
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(x) : "l"(input + idx));
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(m) : "l"(mean + c));
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(var + c));
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(w) : "l"(weight + c));
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(b) : "l"(bias + c));
    // Registry uses f64 internally for precision vs the aten kernel.
    double vd = (double)v + (double)eps;
    double rstd;
    asm("rsqrt.approx.f64 %0, %1;" : "=d"(rstd) : "d"(vd));
    double normed = ((double)x - (double)m) * rstd;
    double out = normed * (double)w + (double)b;
    float rf = (float)out;
    asm volatile("st.global.b32 [%0], %1;" :: "l"(output + idx), "f"(rf));
}
