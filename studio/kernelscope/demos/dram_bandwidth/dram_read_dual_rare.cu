// Conditional-store variant: every vector lane feeds a 64-bit signature.
// magic is a runtime argument, so the compiler must retain the reads.
// With the default magic and benchmark data, checksum outputs stay at -99.
// Persistent variants still perform the cooperative grid barrier's control
// writes; audit_enabled=0 disables per-block audit writes while timing.
// Explicitly stream BOTH full buffers: a0 on side 0, a1 on side 1.
// Every thread reads both sides. No SM map or SM placement is needed.
// n counts floats PER buffer. Pointers must be aligned to 16 bytes.
// out has 2 * gridDim.x * blockDim.x floats (two separate checksums).
#include <cuda_runtime.h>
extern "C" __global__ void dram_read_dual_rare(
    const float* __restrict__ a0, const float* __restrict__ a1,
    float* __restrict__ out, unsigned int n, unsigned long long magic) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int stride = gridDim.x * blockDim.x;
    float4 sum0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 sum1 = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll 4
    for (unsigned int i = tid; i < n / 4; i += stride) {
        float4 x = reinterpret_cast<const float4*>(a0)[i];
        float4 y = reinterpret_cast<const float4*>(a1)[i];
        sum0.x += x.x; sum0.y += x.y; sum0.z += x.z; sum0.w += x.w;
        sum1.x += y.x; sum1.y += y.y; sum1.z += y.z; sum1.w += y.w;
    }
    unsigned int j = (n / 4) * 4 + tid;
    if (j < n) { sum0.x += a0[j]; sum1.x += a1[j]; }
    unsigned long long sig_sum0 =
        (static_cast<unsigned long long>(__float_as_uint(sum0.x + sum0.y)) << 32)
        | __float_as_uint(sum0.z + sum0.w);
    if (sig_sum0 == magic)
        out[tid] = (sum0.x + sum0.y) + (sum0.z + sum0.w);
    unsigned long long sig_sum1 =
        (static_cast<unsigned long long>(__float_as_uint(sum1.x + sum1.y)) << 32)
        | __float_as_uint(sum1.z + sum1.w);
    if (sig_sum1 == magic)
        out[stride + tid] = (sum1.x + sum1.y) + (sum1.z + sum1.w);
}
