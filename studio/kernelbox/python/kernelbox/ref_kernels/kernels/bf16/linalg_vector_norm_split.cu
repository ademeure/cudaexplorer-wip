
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
                             float *sums,
                             unsigned int *counters,
                             unsigned int B,
                             unsigned int M,
                             unsigned int N) {
    (void)M;
    (void)N;
    unsigned int b = blockIdx.x;
    unsigned int part = blockIdx.y;
    if (b >= B || part >= PARTS_STATIC) return;
    const __nv_bfloat16 *base = input + b * COUNT_STATIC;
    unsigned int begin = part * CHUNK_STATIC;
    unsigned int end = begin + CHUNK_STATIC;

    float acc = 0.0f;
    for (unsigned int start = begin + threadIdx.x * 8u;
         start < end;
         start += blockDim.x * 8u) {
        add8(base, start, acc);
    }
    acc = block_sum(acc);
    if (threadIdx.x == 0) {
        atomicAdd(sums + b, acc);
        __threadfence();
        unsigned int ticket = atomicAdd(counters + b, 1u);
        if (ticket == PARTS_STATIC - 1u) {
            output[b] = __float2bfloat16_rn(sqrtf(sums[b]));
        }
    }
}
