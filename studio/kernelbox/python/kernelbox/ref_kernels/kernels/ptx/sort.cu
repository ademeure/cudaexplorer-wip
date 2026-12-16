extern "C" __global__ void k(
    const float *input, float *values, unsigned int rows, unsigned int cols
) {
    unsigned int row = blockIdx.x;
    const float *ri = input + row * cols;
    float *rv = values + row * cols;
    for (unsigned int j = 0; j < cols; j++) {
        float x;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(x) : "l"(ri + j));
        rv[j] = x;
    }
    for (unsigned int i = 0; i < cols; i++) {
        for (unsigned int j = i + 1; j < cols; j++) {
            bool swap = (rv[j] < rv[i]) || (rv[i] != rv[i] && rv[j] == rv[j]);
            if (swap) { float t = rv[i]; rv[i] = rv[j]; rv[j] = t; }
        }
    }
    // Flush back via PTX store loop
    for (unsigned int j = 0; j < cols; j++) {
        asm volatile("st.global.b32 [%0], %1;" :: "l"(rv + j), "f"(rv[j]));
    }
}
