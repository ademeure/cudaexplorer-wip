extern "C" __global__ void k(
    const long *target, float *grad_input,
    unsigned int N, unsigned int C, float inv_N
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int n = idx / C, c = idx % C;
    long t;
    asm volatile("ld.global.b64 %0, [%1];" : "=l"(t) : "l"(target + n));
    float v;
    if (c == (unsigned int)t) { asm("neg.f32 %0, %1;" : "=f"(v) : "f"(inv_N)); }
    else { v = 0.0f; }
    asm volatile("st.global.b32 [%0], %1;" :: "l"(grad_input + idx), "f"(v));
}
