
extern "C" __global__ void k(const __nv_bfloat16 *A, const __nv_bfloat16 *x,
                             __nv_bfloat16 *y, unsigned int d0, unsigned int d1) {
    unsigned int row = blockIdx.x;
    if (row >= d0 || d1 != D1_STATIC) return;
    const __nv_bfloat16 *a = A + row * D1_STATIC;
    float acc = 0.0f;
    #pragma unroll
    for (int it = 0; it < (D1_STATIC / (BLOCK_THREADS * 8)); it++) {
        unsigned int k = ((unsigned int)it * BLOCK_THREADS + threadIdx.x) * 8u;
        uint4 av = *reinterpret_cast<const uint4*>(a + k);
        uint4 xv = *reinterpret_cast<const uint4*>(x + k);
        unsigned int aa[4] = {av.x, av.y, av.z, av.w};
        unsigned int xx[4] = {xv.x, xv.y, xv.z, xv.w};
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float a0, a1, x0, x1;
            bf16x2_to_floats(aa[j], a0, a1);
            bf16x2_to_floats(xx[j], x0, x1);
            acc = fmaf(a0, x0, acc);
            acc = fmaf(a1, x1, acc);
        }
    }
    acc = block_sum(acc);
    if (threadIdx.x == 0) y[row] = __float2bfloat16_rn(acc);
}
