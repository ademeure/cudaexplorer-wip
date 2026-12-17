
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
        unsigned int nw = blockDim.x >> 5u;
        sum = (lane < nw) ? s_sum[lane] : 0.0f;
        ssq = (lane < nw) ? s_ssq[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, offset);
            ssq += __shfl_down_sync(0xffffffffu, ssq, offset);
        }
    }
}
extern "C" __global__ void k(const __nv_bfloat16 *input,
                             __nv_bfloat16 *output,
                             unsigned int rows, unsigned int cols) {
    unsigned int row = blockIdx.x;
    unsigned int tid = threadIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16 *ri = input + row * cols;
    float sum = 0.0f;
    float ssq = 0.0f;
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float x = __bfloat162float(ri[j]);
        sum += x;
        ssq = fmaf(x, x, ssq);
    }
    block_sum2(sum, ssq);
    if (tid == 0u) {
        if (cols <= 1u) {
            output[row] = __float2bfloat16_rn(__int_as_float(0x7fffffff));
            return;
        }
        float inv_n = 1.0f / (float)cols;
        float inv_nm1 = 1.0f / (float)(cols - 1u);
        float var = (ssq - sum * sum * inv_n) * inv_nm1;
        output[row] = __float2bfloat16_rn((var < 0.0f) ? 0.0f : var);
    }
}
