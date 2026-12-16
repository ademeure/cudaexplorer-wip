
extern "C" __global__ void k(const __nv_bfloat16 *input, const __nv_bfloat16 *target,
                             __nv_bfloat16 *output, unsigned int n) {
    float *sum = reinterpret_cast<float*>(output + 2);
    unsigned int *counter = reinterpret_cast<unsigned int*>(output + 4);
    unsigned int base = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
    float acc = 0.0f;
    if (base + 7u < n) {
        uint4 xv = *reinterpret_cast<const uint4*>(input + base);
        uint4 yv = *reinterpret_cast<const uint4*>(target + base);
        unsigned int xx[4] = {xv.x, xv.y, xv.z, xv.w};
        unsigned int yy[4] = {yv.x, yv.y, yv.z, yv.w};
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float x0, x1, y0, y1;
            bf16x2_to_floats(xx[j], x0, x1);
            bf16x2_to_floats(yy[j], y0, y1);
            float d0 = x0 - y0;
            float d1 = x1 - y1;
            acc = fmaf(d0, d0, acc);
            acc = fmaf(d1, d1, acc);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            unsigned int i = base + (unsigned int)j;
            if (i < n) {
                float d = __bfloat162float(input[i]) - __bfloat162float(target[i]);
                acc = fmaf(d, d, acc);
            }
        }
    }
    acc = block_sum(acc);
    if (threadIdx.x == 0) {
        atomicAdd(sum, acc);
        __threadfence();
        unsigned int ticket = atomicAdd(counter, 1u);
        if (ticket == gridDim.x - 1u) output[0] = __float2bfloat16_rn(*sum / (float)n);
    }
}
