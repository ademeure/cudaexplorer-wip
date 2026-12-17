// TUTORIAL: softmax_rows. One reciprocal for a whole row.
// Each block normalizes 4,096 values. Follow the row maximum and sum,
// then compare the inline reciprocal with CUDA division.

#define ROW_THREADS 256
// A fixed width gives every thread the same number of iterations.
#define COLS 4096

// Each call is five SHFL.BFLY rows, after which every lane holds the result.
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

extern "C" __global__ void __launch_bounds__(ROW_THREADS)
softmax_rows(const float* __restrict__ in, float* __restrict__ out) {
    __shared__ float red[ROW_THREADS / 32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    constexpr int n4 = COLS / 4;                    // float4s per row
    const float4* src = reinterpret_cast<const float4*>(in + (size_t)blockIdx.x * COLS);
    float4* dst = reinterpret_cast<float4*>(out + (size_t)blockIdx.x * COLS);

    // Reduce within a warp, then exchange eight partial maxima in shared memory.
    float m = -INFINITY;
    #pragma unroll
    for (int j = 0; j < n4 / ROW_THREADS; ++j) {
        const int i = threadIdx.x + j * ROW_THREADS;
        float4 v = src[i];
        m = fmaxf(m, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    m = warp_max(m);
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = lane < ROW_THREADS / 32 ? red[lane] : -INFINITY;
    m = warp_max(m);                                // every thread now holds the row max
    __syncthreads();                                // red[] is reused below

    // Subtracting the maximum keeps every exponential at or below one.
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < n4 / ROW_THREADS; ++j) {
        const int i = threadIdx.x + j * ROW_THREADS;
        float4 v = src[i];
        s += __expf(v.x - m) + __expf(v.y - m) + __expf(v.z - m) + __expf(v.w - m);
    }
    s = warp_sum(s);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    s = lane < ROW_THREADS / 32 ? red[lane] : 0.0f;
    s = warp_sum(s);                                // every thread now holds the row sum

    // Start with a reciprocal estimate. If r is close to 1/s, the correction
    // r * (1 - s * r) is small. Find the two fused operations in SASS.
    float inv;
    __sass__(in(s), out(inv)) {
        MUFU.RCP V0, $s
        FFMA V1, -$s, V0, 1
        FFMA $inv, V0, V1, V0
    } else {
        inv = 1.0f / s;
    }

    // Normalize four adjacent values per thread.
    #pragma unroll
    for (int j = 0; j < n4 / ROW_THREADS; ++j) {
        const int i = threadIdx.x + j * ROW_THREADS;
        float4 v = src[i];
        float4 r;
        r.x = __expf(v.x - m) * inv;
        r.y = __expf(v.y - m) * inv;
        r.z = __expf(v.z - m) * inv;
        r.w = __expf(v.w - m) * inv;
        dst[i] = r;
    }
}

// Trace one warp on each path. Does the correction change the last bit?
