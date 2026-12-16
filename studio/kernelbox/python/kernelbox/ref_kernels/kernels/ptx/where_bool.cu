extern "C" __global__ void k(
    const bool *cond, const float *x, const float *y, float *out, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float xv, yv, rv;
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(xv) : "l"(x + i));
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(yv) : "l"(y + i));
    rv = cond[i] ? xv : yv;
    asm volatile("st.global.b32 [%0], %1;" :: "l"(out + i), "f"(rv));
}
