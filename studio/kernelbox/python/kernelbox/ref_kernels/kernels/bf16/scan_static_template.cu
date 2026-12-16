#include <cuda_bf16.h>
#include <vector_types.h>
#define SCAN_IDENTITY SCAN_IDENTITY_VALUE
#define SCAN_OP(a, b) SCAN_OP_EXPR
#define SCAN_ITEMS ((COLS_STATIC + BDIM_STATIC - 1) / BDIM_STATIC)
#define SCAN_WARPS ((BDIM_STATIC + 31) / 32)
#define SCAN_VEC_FAST (((SCAN_ITEMS == 4) || (SCAN_ITEMS == 8)) && (COLS_STATIC == (BDIM_STATIC * SCAN_ITEMS)))
#if SCAN_VEC_FAST
static __device__ __forceinline__ float _bf16_bits_to_float(unsigned int bits) {
    return __bfloat162float(__ushort_as_bfloat16((unsigned short)bits));
}
static __device__ __forceinline__ unsigned int _pack_bf16x2(float lo, float hi) {
    unsigned int l = (unsigned int)__bfloat16_as_ushort(__float2bfloat16_rn(lo));
    unsigned int h = (unsigned int)__bfloat16_as_ushort(__float2bfloat16_rn(hi));
    return l | (h << 16);
}
#endif
extern "C" __global__ void k(const __nv_bfloat16 *input, __nv_bfloat16 *output,
                             unsigned int d0) {
    __shared__ float warp_prefix[SCAN_WARPS];
    unsigned int row = blockIdx.x;
    if (row >= d0) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    const __nv_bfloat16 *ri = input + row * COLS_STATIC;
    __nv_bfloat16 *ro = output + row * COLS_STATIC;

    float vals[SCAN_ITEMS];
    float thread_acc = SCAN_IDENTITY;
#if (SCAN_ITEMS == 8) && (COLS_STATIC == (BDIM_STATIC * 8))
    uint4 packed = reinterpret_cast<const uint4 *>(ri)[tid];
    thread_acc = SCAN_OP(thread_acc, _bf16_bits_to_float(packed.x));
    vals[0] = thread_acc;
    thread_acc = SCAN_OP(thread_acc, _bf16_bits_to_float(packed.x >> 16));
    vals[1] = thread_acc;
    thread_acc = SCAN_OP(thread_acc, _bf16_bits_to_float(packed.y));
    vals[2] = thread_acc;
    thread_acc = SCAN_OP(thread_acc, _bf16_bits_to_float(packed.y >> 16));
    vals[3] = thread_acc;
    thread_acc = SCAN_OP(thread_acc, _bf16_bits_to_float(packed.z));
    vals[4] = thread_acc;
    thread_acc = SCAN_OP(thread_acc, _bf16_bits_to_float(packed.z >> 16));
    vals[5] = thread_acc;
    thread_acc = SCAN_OP(thread_acc, _bf16_bits_to_float(packed.w));
    vals[6] = thread_acc;
    thread_acc = SCAN_OP(thread_acc, _bf16_bits_to_float(packed.w >> 16));
    vals[7] = thread_acc;
#elif (SCAN_ITEMS == 4) && (COLS_STATIC == (BDIM_STATIC * 4))
    uint2 packed = reinterpret_cast<const uint2 *>(ri)[tid];
    thread_acc = SCAN_OP(thread_acc, _bf16_bits_to_float(packed.x));
    vals[0] = thread_acc;
    thread_acc = SCAN_OP(thread_acc, _bf16_bits_to_float(packed.x >> 16));
    vals[1] = thread_acc;
    thread_acc = SCAN_OP(thread_acc, _bf16_bits_to_float(packed.y));
    vals[2] = thread_acc;
    thread_acc = SCAN_OP(thread_acc, _bf16_bits_to_float(packed.y >> 16));
    vals[3] = thread_acc;
#else
#pragma unroll
    for (unsigned int k = 0; k < SCAN_ITEMS; k++) {
        unsigned int j = tid * SCAN_ITEMS + k;
        if (j < COLS_STATIC) {
            thread_acc = SCAN_OP(thread_acc, __bfloat162float(ri[j]));
            vals[k] = thread_acc;
        } else {
            vals[k] = SCAN_IDENTITY;
        }
    }
#endif

    float x = thread_acc;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        float y = __shfl_up_sync(0xffffffffu, x, offset);
        if (lane >= (unsigned int)offset) x = SCAN_OP(y, x);
    }
    float thread_excl = __shfl_up_sync(0xffffffffu, x, 1);
    if (lane == 0) thread_excl = SCAN_IDENTITY;
    if (lane == 31) warp_prefix[warp] = x;
    __syncthreads();

    if (warp == 0) {
        unsigned int num_warps = SCAN_WARPS;
        float w = (lane < num_warps) ? warp_prefix[lane] : SCAN_IDENTITY;
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            float y = __shfl_up_sync(0xffffffffu, w, offset);
            if (lane >= (unsigned int)offset) w = SCAN_OP(y, w);
        }
        float excl = __shfl_up_sync(0xffffffffu, w, 1);
        if (lane == 0) excl = SCAN_IDENTITY;
        if (lane < num_warps) warp_prefix[lane] = excl;
    }
    __syncthreads();

    float prefix = SCAN_OP(warp_prefix[warp], thread_excl);
#if (SCAN_ITEMS == 8) && (COLS_STATIC == (BDIM_STATIC * 8))
    uint4 outv;
    outv.x = _pack_bf16x2(SCAN_OP(prefix, vals[0]), SCAN_OP(prefix, vals[1]));
    outv.y = _pack_bf16x2(SCAN_OP(prefix, vals[2]), SCAN_OP(prefix, vals[3]));
    outv.z = _pack_bf16x2(SCAN_OP(prefix, vals[4]), SCAN_OP(prefix, vals[5]));
    outv.w = _pack_bf16x2(SCAN_OP(prefix, vals[6]), SCAN_OP(prefix, vals[7]));
    reinterpret_cast<uint4 *>(ro)[tid] = outv;
#elif (SCAN_ITEMS == 4) && (COLS_STATIC == (BDIM_STATIC * 4))
    uint2 outv;
    outv.x = _pack_bf16x2(SCAN_OP(prefix, vals[0]), SCAN_OP(prefix, vals[1]));
    outv.y = _pack_bf16x2(SCAN_OP(prefix, vals[2]), SCAN_OP(prefix, vals[3]));
    reinterpret_cast<uint2 *>(ro)[tid] = outv;
#else
#pragma unroll
    for (unsigned int k = 0; k < SCAN_ITEMS; k++) {
        unsigned int j = tid * SCAN_ITEMS + k;
        if (j < COLS_STATIC) {
            ro[j] = __float2bfloat16_rn(SCAN_OP(prefix, vals[k]));
        }
    }
#endif
}
