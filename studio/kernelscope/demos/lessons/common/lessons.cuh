// common/lessons.cuh: the small helpers the lessons share.
//
// Every lesson file includes it as `#include "common/lessons.cuh"` (the
// project root is the include directory). A helper lives here when two or
// more lessons need it and it is not what those lessons are about: a lesson
// whose subject IS a reduction, a shuffle or an approximate instruction
// writes its own copy in its own file, so the code under study sits next to
// its explanation. Everything is __forceinline__: the SASS of a helper is
// inlined into each kernel, and KernelScope attributes it to the lines below
// through the inline chain (sass_provenance shows `file.cu:L > lessons.cuh:N`).
#pragma once

#define KL_FULL_MASK 0xffffffffu

// --- indexing ---------------------------------------------------------------

__host__ __device__ __forceinline__ constexpr int ceil_div(int a, int b) { return (a + b - 1) / b; }

__device__ __forceinline__ int lane_id() { return threadIdx.x & 31; }
__device__ __forceinline__ int warp_id() { return threadIdx.x >> 5; }

// --- warp reductions: every lane of the warp gets the result -----------------

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(KL_FULL_MASK, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(KL_FULL_MASK, v, o));
    return v;
}

__device__ __forceinline__ float warp_min(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fminf(v, __shfl_xor_sync(KL_FULL_MASK, v, o));
    return v;
}

// --- block reductions: every thread of the block gets the result -------------
// blockDim.x must be a multiple of 32 (at most 1024), and every thread of the
// block must call it (it holds two __syncthreads). Calling it twice in a row
// is safe: the second barrier keeps the next call from overwriting `part`
// while a warp still reads it.

__device__ __forceinline__ float block_sum(float v) {
    __shared__ float part[32];
    v = warp_sum(v);
    if (lane_id() == 0) part[warp_id()] = v;
    __syncthreads();
    v = lane_id() < (int)(blockDim.x >> 5) ? part[lane_id()] : 0.0f;
    v = warp_sum(v);
    __syncthreads();
    return v;
}

__device__ __forceinline__ float block_max(float v) {
    __shared__ float part[32];
    v = warp_max(v);
    if (lane_id() == 0) part[warp_id()] = v;
    __syncthreads();
    v = lane_id() < (int)(blockDim.x >> 5) ? part[lane_id()] : -INFINITY;
    v = warp_max(v);
    __syncthreads();
    return v;
}

// --- one instruction each: the hardware's approximate math (MUFU) ------------
// The PTX names the instruction; ptxas emits one MUFU row for each (plus a
// range fix-up for some on some arches: read the SASS).

__device__ __forceinline__ float tanh_approx(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ex2_approx(float x) {    // 2^x
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float rcp_approx(float x) {    // 1 / x
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float rsqrt_approx(float x) {  // 1 / sqrt(x)
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// --- 128-bit accesses (p must be 16-byte aligned) ----------------------------

__device__ __forceinline__ float4 load4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ void store4(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }
