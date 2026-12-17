// Baseline: the classic shared-memory tiled transpose. 32x32 tiles, a
// 32x8 thread block moving 4 rows per thread, a padded tile against bank
// conflicts, 2-byte loads and stores (64 contiguous bytes per warp access).
#include <cuda_bf16.h>

extern "C" __global__ void __launch_bounds__(256)
transpose_bf16(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y, int R, int C) {
    __shared__ __nv_bfloat16 tile[32][33];
    const int c0 = blockIdx.x * 32, r0 = blockIdx.y * 32;
#pragma unroll
    for (int j = 0; j < 32; j += 8)
        tile[threadIdx.y + j][threadIdx.x] = x[(size_t)(r0 + threadIdx.y + j) * C + c0 + threadIdx.x];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 32; j += 8)
        y[(size_t)(c0 + threadIdx.y + j) * R + r0 + threadIdx.x] = tile[threadIdx.x][threadIdx.y + j];
}
