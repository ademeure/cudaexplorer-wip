extern "C" __global__ void k(
    const float *input, float *output, unsigned int rows, unsigned int cols
) {
    unsigned int row = blockIdx.x;
    const float *ri = input + row * cols;
    float *ro = output + row * cols;
    float acc = 0.0f;
    for (unsigned int j = 0; j < cols; j++) {
        float x;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(x) : "l"(ri + j));
        asm("add.rn.f32 %0, %0, %1;" : "+f"(acc) : "f"(x));
        asm volatile("st.global.b32 [%0], %1;" :: "l"(ro + j), "f"(acc));
    }
}
