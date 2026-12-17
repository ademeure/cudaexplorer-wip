// Baseline: one 1024-thread CTA per row, three passes over the row in
// global memory (max, sum of exp, write), 16-byte loads and stores. This is
// the shape of PyTorch's softmax for a large last dimension.
#include <cuda_bf16.h>
#include <cstdint>

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ void unpack8(uint4 u, float* f) {
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 t = __bfloat1622float2(h[j]);
        f[2 * j] = t.x; f[2 * j + 1] = t.y;
    }
}

extern "C" __global__ void __launch_bounds__(1024)
softmax_vocab(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y, int T, int V) {
    __shared__ float red[32];
    __shared__ float bcast;
    const int row = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)row * V);
    uint4* yr = reinterpret_cast<uint4*>(y + (size_t)row * V);
    const int n8 = V / 8;

    float m = -INFINITY;
    for (int i = threadIdx.x; i < n8; i += blockDim.x) {
        float f[8]; unpack8(xr[i], f);
#pragma unroll
        for (int j = 0; j < 8; ++j) m = fmaxf(m, f[j]);
    }
    m = warp_max(m);
    if (lane == 0) red[warp] = m;
    __syncthreads();
    if (warp == 0) {
        float v = warp_max(lane < (blockDim.x >> 5) ? red[lane] : -INFINITY);
        if (lane == 0) bcast = v;
    }
    __syncthreads();
    m = bcast;

    float s = 0.f;
    for (int i = threadIdx.x; i < n8; i += blockDim.x) {
        float f[8]; unpack8(xr[i], f);
#pragma unroll
        for (int j = 0; j < 8; ++j) s += __expf(f[j] - m);
    }
    s = warp_sum(s);
    __syncthreads();
    if (lane == 0) red[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float v = warp_sum(lane < (blockDim.x >> 5) ? red[lane] : 0.f);
        if (lane == 0) bcast = v;
    }
    __syncthreads();
    const float inv = 1.f / bcast;

    for (int i = threadIdx.x; i < n8; i += blockDim.x) {
        float f[8]; unpack8(xr[i], f);
        uint4 o;
        __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            h[j] = __floats2bfloat162_rn(__expf(f[2 * j] - m) * inv, __expf(f[2 * j + 1] - m) * inv);
        yr[i] = o;
    }
}
