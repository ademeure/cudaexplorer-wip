#include <cuda_bf16.h>
#include <vector_types.h>
static __device__ __forceinline__ float _bf16_bits_to_float(unsigned int bits) {
    return __bfloat162float(__ushort_as_bfloat16((unsigned short)bits));
}
static __device__ __forceinline__ void _consider(float v, unsigned int j,
                                                 float &best,
                                                 unsigned int &best_idx) {
    if ((CMP_EXPR) || (v == best && j < best_idx)) {
        best = v;
        best_idx = j;
    }
}
extern "C" __global__ void k(const __nv_bfloat16 *input, __nv_bfloat16 *output,
                             unsigned int d0, unsigned int d1) {
    __shared__ float sm_val[32];
    __shared__ unsigned int sm_idx[32];
    unsigned int row = blockIdx.x;
    if (row >= d0) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    const __nv_bfloat16 *ri = input + row * d1;
    float best = INIT_BEST;
    unsigned int best_idx = 0xffffffffu;
    if ((d1 & 7u) == 0u) {
        const uint4 *rv = reinterpret_cast<const uint4 *>(ri);
        unsigned int chunks = d1 >> 3;
        for (unsigned int c = tid; c < chunks; c += blockDim.x) {
            uint4 p = rv[c];
            unsigned int j = c << 3;
            _consider(_bf16_bits_to_float(p.x), j, best, best_idx);
            _consider(_bf16_bits_to_float(p.x >> 16), j + 1u, best, best_idx);
            _consider(_bf16_bits_to_float(p.y), j + 2u, best, best_idx);
            _consider(_bf16_bits_to_float(p.y >> 16), j + 3u, best, best_idx);
            _consider(_bf16_bits_to_float(p.z), j + 4u, best, best_idx);
            _consider(_bf16_bits_to_float(p.z >> 16), j + 5u, best, best_idx);
            _consider(_bf16_bits_to_float(p.w), j + 6u, best, best_idx);
            _consider(_bf16_bits_to_float(p.w >> 16), j + 7u, best, best_idx);
        }
    } else {
        for (unsigned int j = tid; j < d1; j += blockDim.x) {
            _consider(__bfloat162float(ri[j]), j, best, best_idx);
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float v = __shfl_down_sync(0xffffffffu, best, offset);
        unsigned int j = __shfl_down_sync(0xffffffffu, best_idx, offset);
        if ((v == v) && ((CMP_EXPR) || (v == best && j < best_idx))) {
            best = v;
            best_idx = j;
        }
    }
    if (lane == 0) {
        sm_val[warp] = best;
        sm_idx[warp] = best_idx;
    }
    __syncthreads();
    if (warp == 0) {
        unsigned int num_warps = (blockDim.x + 31u) >> 5;
        bool active = lane < num_warps;
        best = active ? sm_val[lane] : INIT_BEST;
        best_idx = active ? sm_idx[lane] : 0xffffffffu;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float v = __shfl_down_sync(0xffffffffu, best, offset);
            unsigned int j = __shfl_down_sync(0xffffffffu, best_idx, offset);
            if ((v == v) && ((CMP_EXPR) || (v == best && j < best_idx))) {
                best = v;
                best_idx = j;
            }
        }
        if (lane == 0) output[row] = __float2bfloat16_rn((float)best_idx);
    }
}
