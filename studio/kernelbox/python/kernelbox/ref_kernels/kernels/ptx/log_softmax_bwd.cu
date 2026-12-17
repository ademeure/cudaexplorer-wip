extern "C" __global__ void k(
    const float *grad_output, const float *output, float *grad_input,
    unsigned int rows, unsigned int cols
) {
    __shared__ float sdata[256];
    unsigned int row = blockIdx.x, tid = threadIdx.x;
    const float *go = grad_output + row * cols;
    const float *out = output + row * cols;
    float *gi = grad_input + row * cols;
    float ls = 0.0f;
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float v;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(go + j));
        asm("add.rn.f32 %0, %0, %1;" : "+f"(ls) : "f"(v));
    }
    sdata[tid] = ls; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            float u;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(u) : "f"(sdata[tid]), "f"(sdata[tid+s]));
            sdata[tid] = u;
        }
        __syncthreads();
    }
    float sum_grad = sdata[0];
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float g, o, e, t, r;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(g) : "l"(go + j));
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(o) : "l"(out + j));
        e = expf(o);
        asm("mul.rn.f32 %0, %1, %2;" : "=f"(t) : "f"(e), "f"(sum_grad));
        asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(g), "f"(t));
        asm volatile("st.global.b32 [%0], %1;" :: "l"(gi + j), "f"(r));
    }
}
