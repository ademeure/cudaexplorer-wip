
static __device__ __forceinline__ void add8(const __nv_bfloat16 *base,
                                            unsigned int start,
                                            float &acc) {
    uint4 xv = *reinterpret_cast<const uint4*>(base + start);
    unsigned int xx[4] = {xv.x, xv.y, xv.z, xv.w};
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float x0, x1;
        bf16x2_to_floats(xx[j], x0, x1);
        acc = fmaf(x0, x0, acc);
        acc = fmaf(x1, x1, acc);
    }
}
extern "C" __global__ void k(const __nv_bfloat16 *input,
                             __nv_bfloat16 *output,
                             unsigned int B,
                             unsigned int M,
                             unsigned int N) {
    unsigned int b = blockIdx.x;
    if (b >= B || M * N != COUNT_STATIC) return;
    const __nv_bfloat16 *base = input + b * COUNT_STATIC;
    float acc = 0.0f;
    #pragma unroll
    for (int tile = 0; tile < ITERS; tile++) {
        add8(base, ((unsigned int)tile * BLOCK_THREADS + threadIdx.x) * 8u, acc);
    }
    acc = block_sum(acc);
    if (threadIdx.x == 0) output[b] = __float2bfloat16_rn(sqrtf(acc));
}
