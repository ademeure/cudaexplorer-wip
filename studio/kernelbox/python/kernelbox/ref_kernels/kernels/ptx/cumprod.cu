extern "C" __global__ void k(
    const float *input, float *output, unsigned int rows, unsigned int cols
) {
    __shared__ float buf[32];  // 2 * max blockDim.x (=8) with slack
    unsigned int row = blockIdx.x;
    const float *ri = input + row * cols;
    float *ro = output + row * cols;
    unsigned int nt = blockDim.x;
    float block_total = 1.0f;
    for (unsigned int block_col = 0; block_col < cols; block_col += 2 * nt) {
        unsigned int col1 = block_col + threadIdx.x;
        unsigned int col2 = block_col + nt + threadIdx.x;
        float v1 = 1.0f, v2 = 1.0f;
        if (col1 < cols) asm volatile("ld.global.b32 %0, [%1];" : "=f"(v1) : "l"(ri + col1));
        if (col2 < cols) asm volatile("ld.global.b32 %0, [%1];" : "=f"(v2) : "l"(ri + col2));
        buf[threadIdx.x] = v1;
        buf[nt + threadIdx.x] = v2;
        if (threadIdx.x == 0) {
            float p;
            asm("mul.rn.f32 %0, %1, %2;" : "=f"(p) : "f"(buf[0]), "f"(block_total));
            buf[0] = p;
        }
        __syncthreads();
        for (unsigned int m = 0; (1u << m) < 2 * nt; m++) {
            unsigned int s = 1u << m;
            unsigned int a = ((threadIdx.x >> m) << (m + 1)) | s;
            unsigned int ti = a + (threadIdx.x % s);
            unsigned int si = a - 1;
            if (ti < 2 * nt) {
                float prev = buf[si];
                __syncthreads();
                float p;
                asm("mul.rn.f32 %0, %1, %2;" : "=f"(p) : "f"(prev), "f"(buf[ti]));
                buf[ti] = p;
            }
            __syncthreads();
        }
        if (col1 < cols) asm volatile("st.global.b32 [%0], %1;" :: "l"(ro + col1), "f"(buf[threadIdx.x]));
        if (col2 < cols) asm volatile("st.global.b32 [%0], %1;" :: "l"(ro + col2), "f"(buf[nt + threadIdx.x]));
        block_total = buf[2 * nt - 1];
        __syncthreads();
    }
}
