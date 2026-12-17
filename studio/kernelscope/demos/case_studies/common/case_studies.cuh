// common/case_studies.cuh: the small helpers the case studies share.
//
// Every case study includes it as `#include "common/case_studies.cuh"` (the
// project root is the include directory). A helper lives here when two or more
// case studies need it and it is not what those case studies are about. A case
// study whose subject is a reduction, a shuffle or an asynchronous copy keeps
// its own copy in its own file, so the code under study sits next to its
// explanation. Everything is __forceinline__, so a helper's SASS is inlined
// into each kernel and KernelScope attributes it to these lines through the
// inline chain.
#pragma once

#define CS_FULL_MASK 0xffffffffu

__host__ __device__ __forceinline__ constexpr int ceil_div(int a, int b) { return (a + b - 1) / b; }

__device__ __forceinline__ int lane_id() { return threadIdx.x & 31; }
__device__ __forceinline__ int warp_id() { return threadIdx.x >> 5; }

// A shared-memory address as the 32-bit value PTX's shared-state-space
// instructions (cp.async, ldmatrix, mbarrier, the bulk copies) take.
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }

// Warp reductions: every lane of the warp gets the result.
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(CS_FULL_MASK, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(CS_FULL_MASK, v, o));
    return v;
}
