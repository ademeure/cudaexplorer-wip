extern "C" __global__ void k(
    const float *grad_output, const float *output, float *grad_input,
    unsigned int rows, unsigned int cols
) {
    __shared__ float sd[256];
    unsigned int row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    const float *go = grad_output + row * cols;
    const float *out = output + row * cols;
    float *gi = grad_input + row * cols;
    float ls = 0.0f;
    for (unsigned int j = tid * 4; j < cols; j += blockDim.x * 4) {
        float g0, g1, g2, g3;
        asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(g0), "=f"(g1), "=f"(g2), "=f"(g3) : "l"(go + j));
        asm("add.rn.f32 %0, %0, %1;" : "+f"(ls) : "f"(g0));
        asm("add.rn.f32 %0, %0, %1;" : "+f"(ls) : "f"(g1));
        asm("add.rn.f32 %0, %0, %1;" : "+f"(ls) : "f"(g2));
        asm("add.rn.f32 %0, %0, %1;" : "+f"(ls) : "f"(g3));
    }
    sd[tid] = ls; __syncthreads();
    for (unsigned int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (tid < k) { float u; asm("add.rn.f32 %0, %1, %2;" : "=f"(u) : "f"(sd[tid]), "f"(sd[tid+k])); sd[tid] = u; }
        __syncthreads();
    }
    float sum_grad = sd[0];
    for (unsigned int j = tid * 4; j < cols; j += blockDim.x * 4) {
        float g0, g1, g2, g3, o0, o1, o2, o3;
        asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(g0), "=f"(g1), "=f"(g2), "=f"(g3) : "l"(go + j));
        asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(o0), "=f"(o1), "=f"(o2), "=f"(o3) : "l"(out + j));
        float r0, r1, r2, r3, e, t;
        // gi = go - exp(out) * sum_grad, using ex2.approx
        #define LSB_ONE(gn, on, rn)             asm("mul.f32 %0, %1, 0f3FB8AA3B;" : "=f"(t) : "f"(on));             asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(t));             asm("mul.rn.f32 %0, %1, %2;" : "=f"(t) : "f"(e), "f"(sum_grad));             asm("sub.rn.f32 %0, %1, %2;" : "=f"(rn) : "f"(gn), "f"(t));
        LSB_ONE(g0, o0, r0)
        LSB_ONE(g1, o1, r1)
        LSB_ONE(g2, o2, r2)
        LSB_ONE(g3, o3, r3)
        #undef LSB_ONE
        asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};"
                     :: "l"(gi + j), "f"(r0), "f"(r1), "f"(r2), "f"(r3));
    }
}
