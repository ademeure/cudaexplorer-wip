
extern "C" __global__ void k(const __nv_bfloat16 *A, const __nv_bfloat16 *x,
                             __nv_bfloat16 *y, unsigned int d0, unsigned int d1) {
    unsigned int row = blockIdx.x;
    if (row >= d0) return;
    const __nv_bfloat16 *a = A + row * d1;
    float acc = 0.0f;
    if ((d1 & 7u) == 0u) {
        for (unsigned int k = threadIdx.x * 8u; k < d1; k += blockDim.x * 8u) {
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
    } else {
        for (unsigned int k = threadIdx.x; k < d1; k += blockDim.x) {
            acc = fmaf(__bfloat162float(a[k]), __bfloat162float(x[k]), acc);
        }
    }
    acc = block_sum(acc);
    if (threadIdx.x == 0) y[row] = __float2bfloat16_rn(acc);
}
