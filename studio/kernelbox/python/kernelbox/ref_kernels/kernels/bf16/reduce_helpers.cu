
// Shared bf16 block-wide helpers. WARP_COUNT controls cross-warp
// combine width; defaults to blockDim.x >> 5 so any block size works.
#ifndef WARP_COUNT
#define WARP_COUNT (blockDim.x >> 5)
#endif

static __device__ __forceinline__ float block_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    __shared__ float warp_sums[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();
    v = (threadIdx.x < WARP_COUNT) ? warp_sums[lane] : 0.0f;
    if (warp == 0) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, offset);
        }
    }
    return v;
}

static __device__ __forceinline__ void bf16x2_to_floats(unsigned int x,
                                                        float &lo, float &hi) {
    __nv_bfloat162 p = *reinterpret_cast<__nv_bfloat162*>(&x);
    lo = __low2float(p);
    hi = __high2float(p);
}

