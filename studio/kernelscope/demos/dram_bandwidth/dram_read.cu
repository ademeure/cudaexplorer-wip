// DRAM read: coalesced 128-bit accesses, four-way unrolling.
// Pointers must be 16-byte aligned and non-overlapping. n counts floats.
// Vector body plus scalar tail supports every n, including zero.
// Read retains four independent accumulators and writes one sum per thread.
// Benchmark plans use 512 MiB per full-sized buffer, well beyond B300 L2.
#include <cuda_runtime.h>
extern "C" __global__ void dram_read(const float* __restrict__ a, float* __restrict__ out, unsigned int n) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int stride = blockDim.x * gridDim.x;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll 4
    for (unsigned int i = tid; i < n / 4; i += stride) {
        float4 x = reinterpret_cast<const float4*>(a)[i];
        acc.x += x.x; acc.y += x.y; acc.z += x.z; acc.w += x.w;
    }
    unsigned int j = (n / 4) * 4 + tid;
    if (j < n) acc.x += a[j];
    out[tid] = (acc.x + acc.y) + (acc.z + acc.w);
}
