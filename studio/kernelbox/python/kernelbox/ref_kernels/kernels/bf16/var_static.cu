
static __device__ __forceinline__ void add_bf16x8(const __nv_bfloat16 *ptr,
                                                  float &sum, float &ssq) {
    uint4 v = *reinterpret_cast<const uint4 *>(ptr);
    unsigned int vv[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        float x0, x1;
        bf16x2_to_floats(vv[i], x0, x1);
        sum += x0;
        sum += x1;
        ssq = fmaf(x0, x0, ssq);
        ssq = fmaf(x1, x1, ssq);
    }
}
static __device__ __forceinline__ void block_sum2(float &sum, float &ssq) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
        ssq += __shfl_down_sync(0xffffffffu, ssq, offset);
    }
#if BDIM_STATIC <= 32
    return;
#else
    __shared__ float s_sum[32];
    __shared__ float s_ssq[32];
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warp = threadIdx.x >> 5u;
    if (lane == 0u) {
        s_sum[warp] = sum;
        s_ssq[warp] = ssq;
    }
    __syncthreads();
    if (warp == 0u) {
        unsigned int nw = (BDIM_STATIC + 31u) >> 5u;
        sum = (lane < nw) ? s_sum[lane] : 0.0f;
        ssq = (lane < nw) ? s_ssq[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, offset);
            ssq += __shfl_down_sync(0xffffffffu, ssq, offset);
        }
    }
#endif
}
extern "C" __global__ void __launch_bounds__(BDIM_STATIC) k(
                             const __nv_bfloat16 *input,
                             __nv_bfloat16 *output,
                             unsigned int rows, unsigned int cols) {
    (void)cols;
    unsigned int row = blockIdx.x;
    unsigned int tid = threadIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16 *ri = input + row * COLS_STATIC;
    float sum = 0.0f;
    float ssq = 0.0f;
#if (COLS_STATIC % (BDIM_STATIC * 8)) == 0
    #pragma unroll
    for (int it = 0; it < VAR_ITERS; it++) {
        unsigned int base = ((unsigned int)it * BDIM_STATIC + tid) * 8u;
        add_bf16x8(ri + base, sum, ssq);
    }
#else
    #pragma unroll
    for (int it = 0; it < VAR_ITERS; it++) {
        unsigned int base = ((unsigned int)it * BDIM_STATIC + tid) * 8u;
        if (base + 7u < COLS_STATIC) {
            add_bf16x8(ri + base, sum, ssq);
        } else if (base < COLS_STATIC) {
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                unsigned int idx = base + (unsigned int)j;
                if (idx < COLS_STATIC) {
                    float x = __bfloat162float(ri[idx]);
                    sum += x;
                    ssq = fmaf(x, x, ssq);
                }
            }
        }
    }
#endif
    block_sum2(sum, ssq);
    if (tid == 0u) {
        if (COLS_STATIC <= 1) {
            output[row] = __float2bfloat16_rn(__int_as_float(0x7fffffff));
            return;
        }
        const float inv_n = 1.0f / (float)COLS_STATIC;
        const float inv_nm1 = 1.0f / (float)(COLS_STATIC - 1);
        float var = (ssq - sum * sum * inv_n) * inv_nm1;
        output[row] = __float2bfloat16_rn((var < 0.0f) ? 0.0f : var);
    }
}
