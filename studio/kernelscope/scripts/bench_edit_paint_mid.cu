// A moderately complex kernel for edit-loop timing: helpers, shared memory, loops, float and integer math.
#include <cstdint>

#define TILE 128
#define TAPS 7

__device__ __forceinline__ uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ float softclip(float v, float k) {
    float a = fabsf(v);
    float s = v / (1.0f + a * k);
    return s * (1.5f - 0.5f * s * s);
}

__device__ float poly_eval(float x, const float* c, int n) {
    float acc = c[n - 1];
    for (int i = n - 2; i >= 0; --i) acc = fmaf(acc, x, c[i]);
    return acc;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ int bucket_of(float v, int nb) {
    int b = __float2int_rd((v + 4.0f) * (nb / 8.0f));
    return min(max(b, 0), nb - 1);
}

__constant__ float kCoef[8] = {0.5f, -0.25f, 0.125f, 0.0625f, -0.03125f, 0.015625f, 0.0078125f, -0.00390625f};
__constant__ float kTap[TAPS] = {0.05f, 0.1f, 0.2f, 0.3f, 0.2f, 0.1f, 0.05f};

extern "C" __global__ void __launch_bounds__(TILE)
mid_kernel(const float* __restrict__ in, float* __restrict__ out, int* __restrict__ hist,
           uint32_t* __restrict__ sig, int n, float gain, uint32_t seed) {
    __shared__ float tile[TILE + TAPS - 1];
    __shared__ int shist[32];
    __shared__ float wsum[TILE / 32];

    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    if (tid < 32) shist[tid] = 0;

    float block_acc = 0.0f;
    uint32_t h = mix32(seed ^ (blockIdx.x * 0x9e3779b9u));
    for (int base = blockIdx.x * TILE; base < n; base += gridDim.x * TILE) {
        // load the tile with a halo
        int gi = base + tid - TAPS / 2;
        tile[tid] = (gi >= 0 && gi < n) ? in[gi] : 0.0f;
        if (tid < TAPS - 1) {
            int gj = base + TILE + tid - TAPS / 2;
            tile[TILE + tid] = (gj >= 0 && gj < n) ? in[gj] : 0.0f;
        }
        __syncthreads();

        // FIR filter over the tile
        float f = 0.0f;
#pragma unroll
        for (int t = 0; t < TAPS; ++t) f = fmaf(tile[tid + t], kTap[t], f);

        // shaping through a polynomial and a soft clip
        float p = poly_eval(f * gain, kCoef, 8);
        float y = softclip(p + 0.25f * f, 0.75f);
        int i = base + tid;
        if (i < n) {
            out[i] = y;
            int b = bucket_of(y, 32);
            atomicAdd(&shist[b], 1);
            uint32_t q = __float_as_uint(y);
            h = mix32(h + (q ^ (uint32_t)i));
            h += (q >> 7) * 0x2545f491u;
        }
        block_acc += y * y;
        __syncthreads();
    }

    // block reduction of the energy
    float w = warp_sum(block_acc);
    if (lane == 0) wsum[warp] = w;
    __syncthreads();
    if (warp == 0) {
        float v = lane < TILE / 32 ? wsum[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) out[n + blockIdx.x] = sqrtf(v / (float)TILE);
    }

    // signature: a rotate-xor chain over the hash
    uint32_t s = h;
    for (int r = 0; r < 5; ++r) {
        s = __funnelshift_l(s, s, 13) ^ (s * 0x01000193u);
        s += (uint32_t)r * 0x165667b1u;
    }
    s ^= __reduce_xor_sync(0xffffffffu, s);
    if (lane == 0) sig[blockIdx.x * (TILE / 32) + warp] = s;

    __syncthreads();
    if (tid < 32) atomicAdd(&hist[tid], shist[tid]);
}
