
extern "C" __global__ void k(const __nv_bfloat16 *a, const __nv_bfloat16 *b,
                             __nv_bfloat16 *out, unsigned int n) {
    float *sum = reinterpret_cast<float*>(out + 2);
    unsigned int *counter = reinterpret_cast<unsigned int*>(out + 4);
    unsigned int base = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
    float acc = 0.0f;
    if (base + 7u < n) {
        uint4 av = *reinterpret_cast<const uint4*>(a + base);
        uint4 bv = *reinterpret_cast<const uint4*>(b + base);
        unsigned int aa[4] = {av.x, av.y, av.z, av.w};
        unsigned int bb[4] = {bv.x, bv.y, bv.z, bv.w};
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float a0, a1, b0, b1;
            bf16x2_to_floats(aa[j], a0, a1);
            bf16x2_to_floats(bb[j], b0, b1);
            acc = fmaf(a0, b0, acc);
            acc = fmaf(a1, b1, acc);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            unsigned int i = base + (unsigned int)j;
            if (i < n) acc = fmaf(__bfloat162float(a[i]), __bfloat162float(b[i]), acc);
        }
    }
    acc = block_sum(acc);
    if (threadIdx.x == 0) {
        atomicAdd(sum, acc);
        __threadfence();
        unsigned int ticket = atomicAdd(counter, 1u);
        if (ticket == gridDim.x - 1u) out[0] = __float2bfloat16_rn(*sum);
    }
}
