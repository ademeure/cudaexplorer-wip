extern "C" __global__ void k(
    const float *input, float *output, unsigned int rows, unsigned int cols
) {
    unsigned int row = blockIdx.x;
    const float *ri = input + row * cols;
    float found = 0.0f;
    for (unsigned int j = 0; j < cols; j++) {
        float v;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(ri + j));
        if (v != 0.0f) { found = 1.0f; break; }
    }
    asm volatile("st.global.b32 [%0], %1;" :: "l"(output + row), "f"(found));
}
