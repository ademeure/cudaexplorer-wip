// DRAM triad: coalesced 128-bit accesses, four-way unrolling.
// Pointers must be 16-byte aligned and non-overlapping. n counts floats.
// Vector body plus scalar tail supports every n, including zero.
// Read retains four independent accumulators and writes one sum per thread.
// Benchmark plans use 512 MiB per full-sized buffer, well beyond B300 L2.
#include <cuda_runtime.h>
extern "C" __global__ void dram_triad(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, unsigned int n) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int stride = blockDim.x * gridDim.x;
    #pragma unroll 4
    for (unsigned int i = tid; i < n / 4; i += stride) {
        float4 x = reinterpret_cast<const float4*>(a)[i];
        float4 y = reinterpret_cast<const float4*>(b)[i];
            x.x = fmaf(2.f, x.x, y.x); x.y = fmaf(2.f, x.y, y.y);
            x.z = fmaf(2.f, x.z, y.z); x.w = fmaf(2.f, x.w, y.w);
        reinterpret_cast<float4*>(out)[i] = x;
    }
    unsigned int j = (n / 4) * 4 + tid;
    if (j < n) out[j] = fmaf(2.f, a[j], b[j]);
}
