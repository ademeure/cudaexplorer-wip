
static __device__ __forceinline__ void add8(const __nv_bfloat16 *base, unsigned int start, float &acc) {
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
extern "C" __global__ void k(const __nv_bfloat16 *input, __nv_bfloat16 *output,
                             unsigned int B, unsigned int M, unsigned int N) {
    unsigned int b = blockIdx.x;
    if (b >= B) return;
    unsigned int count = M * N;
    const __nv_bfloat16 *base = input + b * count;
    float acc = 0.0f;
    if (count == 65536u) {
        #pragma unroll 32
        for (int tile = 0; tile < 32; tile++) {
            add8(base, ((unsigned int)tile * blockDim.x + threadIdx.x) * 8u, acc);
        }
    } else if (count == 131072u) {
        #pragma unroll 64
        for (int tile = 0; tile < 64; tile++) {
            add8(base, ((unsigned int)tile * blockDim.x + threadIdx.x) * 8u, acc);
        }
    } else {
        for (unsigned int start = threadIdx.x * 8u; start < count; start += blockDim.x * 8u) {
            if (start + 7u < count) {
                add8(base, start, acc);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    unsigned int i = start + (unsigned int)j;
                    if (i < count) {
                        float x = __bfloat162float(base[i]);
                        acc = fmaf(x, x, acc);
                    }
                }
            }
        }
    }
    acc = block_sum(acc);
    if (threadIdx.x == 0) output[b] = __float2bfloat16_rn(sqrtf(acc));
}
