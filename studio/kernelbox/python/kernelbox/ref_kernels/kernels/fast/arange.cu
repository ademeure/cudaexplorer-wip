extern "C" __global__ void k(float *out0, float start, float step, unsigned int n) {
    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= n) return;
    float b, r0, r1, r2, r3;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(b) : "f"((float)i), "f"(step), "f"(start));
    asm("mov.b32 %0, %1;" : "=f"(r0) : "f"(b));
    asm("add.rn.f32 %0, %1, %2;" : "=f"(r1) : "f"(b), "f"(step));
    float t;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(t)  : "f"(step), "f"(step));
    asm("add.rn.f32 %0, %1, %2;" : "=f"(r2) : "f"(b), "f"(t));
    asm("add.rn.f32 %0, %0, %1;" : "+f"(t)  : "f"(step));
    asm("add.rn.f32 %0, %1, %2;" : "=f"(r3) : "f"(b), "f"(t));
    asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(out0 + i), "f"(r0), "f"(r1), "f"(r2), "f"(r3));
}
