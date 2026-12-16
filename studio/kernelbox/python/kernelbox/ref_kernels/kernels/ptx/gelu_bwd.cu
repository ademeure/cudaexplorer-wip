extern "C" __global__ void k(
    const float *grad, const float *self, float *out,
    unsigned int approximate, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    float g, x, dy;
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(g) : "l"(grad + i));
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(x) : "l"(self + i));
    if (approximate == 1u) {
        float x2, x3, t, u, th, one_minus_th2, du, left, right;
        asm("mul.rn.f32 %0, %1, %1;" : "=f"(x2) : "f"(x));
        asm("mul.rn.f32 %0, %1, %2;" : "=f"(x3) : "f"(x), "f"(x2));
        asm("fma.rn.f32 %0, %1, 0f3D372713, %2;" : "=f"(t) : "f"(x3), "f"(x));
        asm("mul.rn.f32 %0, %1, 0f3F4C422A;" : "=f"(u) : "f"(t));
        th = tanhf(u);
        asm("mul.rn.f32 %0, %1, %1;" : "=f"(one_minus_th2) : "f"(th));
        asm("sub.rn.f32 %0, 0f3F800000, %1;" : "=f"(one_minus_th2) : "f"(one_minus_th2));
        asm("fma.rn.f32 %0, %1, 0f3E095D4F, 0f3F800000;" : "=f"(du) : "f"(x2));  // 3*0.044715
        asm("mul.rn.f32 %0, %1, 0f3F4C422A;" : "=f"(du) : "f"(du));
        asm("add.rn.f32 %0, %1, 0f3F800000;" : "=f"(left) : "f"(th));
        asm("mul.rn.f32 %0, %1, 0f3F000000;" : "=f"(left) : "f"(left));
        asm("mul.rn.f32 %0, %1, %2;" : "=f"(right) : "f"(x), "f"(one_minus_th2));
        asm("mul.rn.f32 %0, %1, %2;" : "=f"(right) : "f"(right), "f"(du));
        asm("fma.rn.f32 %0, %1, 0f3F000000, %2;" : "=f"(dy) : "f"(right), "f"(left));
    } else {
        float t, cdf, exp_term, x2;
        asm("mul.f32 %0, %1, 0f3F3504F3;" : "=f"(t) : "f"(x));
        float e = erff(t);
        asm("add.f32 %0, %1, 0f3F800000;" : "=f"(cdf) : "f"(e));
        asm("mul.f32 %0, %0, 0f3F000000;" : "+f"(cdf));
        asm("mul.f32 %0, %1, %1;" : "=f"(x2) : "f"(x));
        bool big = isfinite(x) && fabsf(x) > 10.0f;
        if (big) { exp_term = 0.0f; }
        else {
            float neg_half_x2, ee, xc;
            asm("mul.f32 %0, %1, 0fBF000000;" : "=f"(neg_half_x2) : "f"(x2));
            ee = expf(neg_half_x2);
            asm("mul.f32 %0, %1, 0f3ECC4220;" : "=f"(xc) : "f"(x));
            asm("mul.f32 %0, %1, %2;" : "=f"(exp_term) : "f"(xc), "f"(ee));
        }
        asm("add.f32 %0, %1, %2;" : "=f"(dy) : "f"(cdf), "f"(exp_term));
    }
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(g), "f"(dy));
    asm volatile("st.global.b32 [%0], %1;" :: "l"(out + i), "f"(r));
}
