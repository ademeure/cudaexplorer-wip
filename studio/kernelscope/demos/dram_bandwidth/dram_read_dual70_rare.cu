// Conditional-store variant: every vector lane feeds a 64-bit signature.
// magic is a runtime argument, so the compiler must retain the reads.
// With the default magic and benchmark data, checksum outputs stay at -99.
// Persistent variants still perform the cooperative grid barrier's control
// writes; audit_enabled=0 disables per-block audit writes while timing.
// Persistent dual-reader control: same 70+70 SMs and residency as local70.
// Each participating block reads BOTH buffers; every element is read once.
//
// Supported launch: cooperative, grid = physical num_sms, one-dimensional
// block, and dynamic shared memory > half the SM's shared-memory capacity.
// On B300: smem=131072 (SM capacity 233472), block=512 or 1024.
// The initial grid barrier plus one-block/SM occupancy forces every SM to
// host exactly one block before any surplus SM is allowed to return.
//
// sm_side is CUDA Explorer's 256-byte {fill="sm_side"} map. Each entry packs
// side in bit 7 and the rank WITHIN that side in bits 0..6; 0xff is invalid.
// out holds 2*140*blockDim.x floats: one checksum per thread per buffer.
// audit holds gridDim.x uint32 words: (smid << 8) | map_entry per block.
// No counters need resetting between benchmark repetitions.
#include <cuda_runtime.h>
#include <cooperative_groups.h>
extern "C" __global__ void dram_read_dual70_rare(
    const float* __restrict__ a0, const float* __restrict__ a1,
    const unsigned char* __restrict__ sm_side, float* __restrict__ out,
    unsigned int* __restrict__ audit, unsigned int n, unsigned long long magic, unsigned int audit_enabled) {
    extern __shared__ volatile unsigned char residency[];
    if (threadIdx.x == 0) residency[0] = 0;
    auto all = cooperative_groups::this_grid();
    if (!all.is_valid()) { asm volatile("trap;"); return; }
    // Check the launch size and the minimum side population before syncing.
    if (threadIdx.x == 0) {
        unsigned int total = 0, eligible0 = 0, eligible1 = 0;
        for (unsigned int j = 0; j < 256; ++j) {
            unsigned int e = sm_side[j];
            if (e != 255) {
                ++total;
                if ((e & 127) < 70) {
                    if (e >> 7) ++eligible1; else ++eligible0;
                }
            }
        }
        if (gridDim.x != total || eligible0 != 70 || eligible1 != 70)
            asm volatile("trap;");
    }
    all.sync();
    unsigned int smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    if (smid >= 256) { asm volatile("trap;"); return; }
    unsigned int e = sm_side[smid];
    if (e == 255) { asm volatile("trap;"); return; }
    if (threadIdx.x == 0 && audit_enabled) audit[blockIdx.x] = (smid << 8) | e;
    unsigned int rank = e & 127;
    if (rank >= 70) return;
    unsigned int side = e >> 7;
    unsigned int tid = (side * 70 + rank) * blockDim.x + threadIdx.x;
    unsigned int stride = 140 * blockDim.x;
    float4 sum0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 sum1 = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll 8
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
